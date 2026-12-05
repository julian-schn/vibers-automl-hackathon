# Backend API — frontend handoff

FastAPI backend for the CRISP-DM AutoML workflow (see `docs/scaffold.excalidraw`).
Contract: [`openapi.json`](./openapi.json) (regenerate with `python scripts/export_openapi.py`).
Interactive docs while the server runs: <http://localhost:8000/docs>.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
.venv/bin/uvicorn src.api.main:app --reload          # http://localhost:8000
```

Without the server (no LLM calls, gates auto-approved):

```bash
.venv/bin/python run_pipeline.py --preset quick        # or full; writes outputs/submission.csv
.venv/bin/python -m src.predict --model-id mdl_xxx --input data/test_features.csv --out outputs/submission.csv
```

`run_pipeline.py` sets `AUTOML_NO_LLM=1` so every agent uses its rule-based fallback and the
result is deterministic. Set the same variable on the server to switch all LLM calls off.
`--docs PATH [PATH …]` passes project documents to the requirements agent (a directory expands to
its `*.md` / `*.txt`); default: `README.md docs/problem_brief.md docs/data_dictionary.md`.

A lean reference frontend (vanilla JS, no build) is served at <http://localhost:8000/ui/>
from `frontend/`. Run without `--reload` while training: a reload restarts the worker
(interrupted runs resume on startup, but lose the in-flight phase).

CORS allows `http://localhost:3000` and `http://localhost:5173` by default
(override: `AUTOML_CORS_ORIGINS='["http://localhost:4200"]'`).
No API key needed: every agent has a deterministic fallback.

Generate a typed client, e.g. `npx openapi-typescript docs/api/openapi.json -o src/api.d.ts`.

## User flow → endpoints

```text
 1. upload CSV               POST /datasets                  (multipart "file")  -> dataset_id
    (optional test CSV)      POST /datasets                                       -> test_dataset_id
 2. describe use case        POST /runs {dataset_id, prompt, test_dataset_id?, budget_preset, docs?}
 3. watch progress           GET  /runs/{id}/events          (SSE)
 4. G1: confirm task         GET  /runs/{id}/task-spec       -> show + let user edit
                             PUT  /runs/{id}/task-spec       (optional edit)
                             POST /runs/{id}/gates/G1/approve {approved, comment}
 5. G2: confirm profile      GET  /runs/{id}/profile         -> column types, drops, CV strategy
                             POST /runs/{id}/gates/G2/approve
 6. training (automatic)     events: experiment_logged, gate_passed/failed (G3-G5)
 7. results                  GET  /runs/{id}/experiments, /runs/{id}/evaluation (confusion matrix)
                             GET  /runs/{id}/submission      (CSV download, if test set given)
 8. use the model            POST /models/{model_id}/predict  {rows:[{...}], top_k, explain}
                             POST /models/{model_id}/predict/batch  (CSV in, CSV out)
    (German UI text)         lang: "de" / ?lang=de on predict, batch and summary (see Localization)
```

Validation split (AGENTS.md section 4, pipeline.md Beschluss #1): stratified k-fold by default.
The main split becomes grouped only when (a) the task spec names a `group_column` at G1, or
(b) more than 20 % of test rows carry a value of a categorical key that never occurs in train
(`profile.quality.test_overlap.unseen_share`); validation must then face new groups like the
test set does. A key that only *looks* like a grouping key by name
(`profile.cv_strategy.robustness_group_column`) is re-scored grouped on the `full` preset and
returned as `evaluation.robustness`. Without a test dataset, rule (b) cannot fire.

The profiler (Phase 2) is a script, not an LLM agent. It only *marks* ballast
(`profile.drop_candidates` with reason `constant | near_constant | identical | id`,
`profile.duplicates` for repeated rows); data preparation decides what to remove, and duplicate
rows are never merged. `profile.scope` says whether training uses all labelled rows or a
stratified sample: a preset's `sample_rows` and `max_memory_mb` (`configs/base.yaml`) are the
budget, and classes under 30 rows are never sampled down. An ID is an integer or text column
where at least 99 % of rows hold a distinct value; unique floats count as measurements.

`profile.json` is for scripts and the UI. LLM prompts get `profile_llm.json`
(`GET /runs/{id}/profile/llm`, built by `src/pipeline/llm_view.py:profile_for_llm`): the
top-N columns by mutual information plus target, quality, scope and CV summaries, shrunk until
it fits ~4k tokens. Tokens are estimated as compact-JSON characters / 4, so the number is
provider-neutral, not exact. It carries column and class names, never cell values. The retail
data fits whole (all 37 columns, ~900 tokens); wide data loses its lowest-signal columns first.

`GET /runs/{id}/schema` returns the run's generated `schema.py` (pandera) as text. It is
standalone: `validate(df)` raises on a missing feature column, a value of the wrong kind
(text in a numeric column, a fraction in an integer column, an unparseable date) or a missing
value in a column that had none in train or test. A category outside the known set (≤ 50
levels) only warns, since the models handle unseen levels. The target is not in the schema and
extra columns are allowed, so test features and full training rows both validate.

Data preparation (Phase 3) removes only IDs and truly constant columns; near-constant and
identical columns stay. `GET /runs/{id}/feature-plan` returns the switches for the generic
generators in `src/features/generators.py`: pairwise date differences, far-future date flags,
missing flags, `equality_flags` (column pairs with a shared vocabulary whose equality varies,
e.g. ordered vs delivered quantity) and `frequency_encoding` (share of rows per level for
categoricals with ≥ 3 levels). Which pairs and frequencies are used is learned inside each CV
fold; unseen levels get frequency 0. A column with one value plus gaps counts as near-constant,
not constant, so it is kept (its missing flag carries the signal).

The `feature` agent (LLM, step 3b) may propose up to 5 extra features as JSON ops:
`date_diff(a,b)`, `eq_flag(a,b)`, `ratio(a,b)`, `is_value(a,value)` (`src/features/spec.py`). It
sees only the compact profile, never rows. Ops with unknown columns or wrong types are rejected,
never executed. Each valid op costs one small CV run (100-tree LightGBM on the run's folds) and is
kept only if Macro-F1 improves by ≥ 0.002; kept ops land in `feature_plan.extra`. Without an LLM
(or with `AUTOML_NO_LLM`) nothing extra is added and no ablation runs. Phase 3 writes
`pipeline.yaml` (unfitted recipe), `feature_set.json` (every feature with its `origin`: raw,
date_diff, special_value, missing_flag, eq_flag, frequency, llm, plus ablation results) and
`folds.json`. Gate G3 runs the fixed checks in `src/features/checks.py` (target not a feature,
every row in a fold, categories learned on the training fold only, no feature equal to the
target, stable output columns); the tests use the same function.

`budget_preset: "quick"` (default) finishes in ~45 s on the full train set — use it while developing.
`"full"` is the submission-quality run.

Rejecting a gate (`approved: false`) re-runs that phase. For G1 the `comment` is appended to
the prompt; editing the task_spec via `PUT` first makes the edit stick.

## Run state

`GET /runs/{id}` returns `status` (`queued | running | awaiting_approval | completed | failed`),
`phase` (`business_understanding … deployment`), `gates[]` (G1–G5 with `status`, `reason`,
`human`), `best_metrics`, `model_id`, `token_usage` (total per agent), `tokens_by_phase`
(`{phase: {agent: {prompt, completion}}}`), `phase_timings` (compute seconds per phase, time
waiting at a gate is not counted), `rollbacks` (No-Go rollbacks used, max 1), `error`.
The same object is stored as `outputs/runs/<id>/run_state.json` (runs written before were
`run.json`, which is still read).

### Phase 1: requirements agent

`POST /runs` takes optional `docs` (`{name: plain text}`). Without it the repo's `README.md`,
`docs/problem_brief.md` and `docs/data_dictionary.md` are used, so pass your own docs for another
dataset. Each document is clipped (6,000 chars, 18,000 total). The LLM sees the prompt, the docs
and the CSV header only, never cell values.

`task_spec` gains `constraints` (`cpu_only`, `explainable_required`, `proba_required`,
`fast_inference`, `requested_models`), `candidate_models[]{name, reason}` and
`excluded_models[]{name, reason}`. The prefilter uses `configs/model_catalog.yaml` (one row per
model: `explainable, cpu, categorical, class_weight, proba, speed`) and removes a model only for
a hard constraint stated in the prompt or docs. LightGBM is never removed unless the user asks
for other models only ("only CatBoost"). G1 also checks that the task_spec is complete
(target, metric, output columns, budget, at least one candidate).

The agent was renamed `business` → `requirements`; overrides under `business:` in
`configs/agents.local.yaml` still apply.

### Phase 5: validator recomputes, FPR

The validator re-scores `oof_proba.npy` + `best_model.json` (class weights applied) with
`baseline/evaluate.py`, independent of the experimenter, and extends `GET /runs/{id}/evaluation`
(`cv_report.json`) with:

| Field | Meaning |
|---|---|
| `fpr` | `{per_class: {label: FP/(FP+TN)}, macro}` (lower is better) |
| `fold_spread` | Macro-F1 across CV folds: `{mean, std, min, max}` |
| `weakest_classes` | 3 lowest-F1 classes: `{label, f1, recall, fpr, support}` |
| `baseline_gap` | selected minus DecisionTree, per metric |
| `recomputed` | `{matches, max_abs_diff}`: validator vs Phase 4 numbers |
| `robustness` | grouped CV re-score, now run by the validator in Phase 5 (was Phase 4) |

`evaluation_report.md` in the run folder is the human-readable version.

### Phase 6: project packager

After the submission check, every run writes `project/` and `project.zip` into its run folder:
a runnable inference project for the deployed model.

| File | What |
|---|---|
| `predict.py` | CLI `python predict.py --input rows.csv --out predictions.csv` (schema check first, `--no-check` skips it) and `predict(df)` |
| `model/model.joblib`, `model/meta.json` | fitted pipeline and its metadata (classes, input columns, class weights) |
| `schema.py` | pandera schema of the input columns (from Phase 2) |
| `model_card.md` | copied if the run has one (#34) |
| `src/` | only the AutoML modules the pickled pipeline imports (found from the pickle) |
| `requirements.txt` | pinned, inference only (no FastAPI, no LLM client) |
| `tests/` | 5 fixed tests: CLI smoke, schema, output format, reproducibility, missing column; with 25 sample rows and their expected labels |

Template: `templates/project/` (placeholders `{{target}}`, `{{run_id}}`, …). Code: `src/deploy/packager.py`.

### Phase 6: downloads

| Endpoint | Returns |
|---|---|
| `GET /runs/{id}/model-card` | `model_card.md` as `text/markdown` (#34) |
| `GET /runs/{id}/project` | `project.zip` as `application/zip`: predict CLI, model, schema, tests (#35) |

Both answer **409** "not produced yet" until deployment has run, like every other run artifact.
The frontend shows "Download project (zip)", "Download model card" and the card text in the
"Use the model" section once the card exists.

### Hard budget

`task_spec.budget.max_minutes` and `max_tokens` are hard limits for one run. Defaults come from
the preset in `configs/base.yaml` (`quick`: 3 min, `full`: 10 min, both 50,000 tokens); editing
the task_spec at G1 overrides them.

- **Time** is checked between phases and between experiments. On overrun the remaining
  experiments and the optional robustness check are skipped and the best model so far is deployed.
- **Tokens:** an agent does not start an LLM call if fewer tokens are left than the call may use
  (`max_tokens` of that agent in `configs/agents.yaml`); it uses its rule-based fallback instead.
- Every budget hit is a `decision` event from `orchestrator` with `source: "rules"`.

G4 (best CV Macro-F1 **≥** DecisionTree baseline, same folds) is a *soft* gate: a failed G4 is
shown but the run still deploys.

### Phase 4 screening (#15)

Modeling no longer runs three fixed LightGBM configs. It runs the two brief baselines (Dummy,
DecisionTree) and then every model in `task_spec.candidate_models`, cheap → expensive by catalog
`speed`, with default params (`src/models/portfolio.py`). The top 2 by CV Macro-F1 are stored for
tuning; the best one is deployed.

- `experiments.jsonl` / `GET /runs/{id}/experiments`: baselines are entries too. New optional
  fields per entry: `model`, `variant` (`tree | linear | baseline`), `kind` (`baseline | candidate`),
  `fold_macro_f1[]`, `tokens`. Older files without them still load. `kept` means "best candidate
  so far" and is always `false` for baselines.
- `best_model.json` gains `model`, `variant`, `top[]` and `baselines`; deployment refits that
  model on its variant. Model `meta.json` gains `model_name` and `variant`; `drivers` is empty for
  models without importances.
- Presets: `candidates` is replaced by `max_models` (`null` = screen all candidates) and
  `catboost_iterations` (CatBoost with 16 classes is the slow one; capped separately).
- Variants: `categorical: true` models (LightGBM, CatBoost) use `tree`; LogisticRegression and
  ExtraTrees use `linear` (sklearn trees need numeric input).
- A candidate that raises is logged as a discard decision and skipped; one scoring below the
  Dummy baseline carries the reason in `comment`.

### Phase 4 tuning, ensemble, weight vector (#16)

After screening, `tune_and_select` (`src/agents/experimenter.py`) tunes the top 2, may average
them, and may add a per-class weight vector. Each step is kept only if it raises CV Macro-F1, and
each one is an agent decision with `inputs.before` / `inputs.after`.

- Preset key `tune_trials` (`quick` 3, `full` 15): fixed Optuna TPE trials (seed 42) over the
  top 2. These values were picked without a timing run. The remaining time budget is
  only an emergency brake. The `experimenter` agent (now enabled in `configs/agents.yaml`) picks
  how to split the trials from a fixed menu; without an LLM the split is equal.
- `experiments.jsonl`: new `kind` values `tuning` (one line per trial) and `ensemble`.
- `best_model.json`: `model` is `"ensemble"` when the mean of the top 2 won. In that case `params`
  is `{}`, `variant` is e.g. `tree+linear`, and the parts are in `members[]`
  (`model, variant, params, macro_f1, fold_macro_f1`). `members[]` is always present, with one
  entry for a single model. `class_weights` (`{class: w}` or `null`), `selection` (Macro-F1 per
  step) and `fold_macro_f1` are new. `metrics` and `cv_report.json` describe the final selection.
- Gotcha: `oof_proba.npy` stays **unweighted**. Labels are `argmax(p · w)` with `class_weights`.
  The same holds for deployment: the model's `predict_proba` and `confidence` / `top_k` in
  `/predict` are unweighted; only `label` and `submission.csv` use the weights. Model `meta.json`
  gains `class_weights` and `members`. An ensemble is saved as `src.models.ensemble.MeanEnsemble`.

### Phase 5 leakage audit and Go / No-Go (#31)

`GET /runs/{id}/decision` returns `decision.json`: `verdict` (`go` / `no_go`), `action`
(`deploy` / `rollback` / `ship_best_so_far`), `reason`, `rollback_phase`, `criteria[]`
(`target_metric`, `runtime`, `tokens`, each `met` / `not_met` / `not_measured`) and
`leakage_findings[]`. It returns 409 until evaluation has run. `leakage_audit.json` sits next to it
in the run folder; it has no endpoint of its own.

- G5 now follows the decision and is soft. A No-Go rolls back once (`run.rollbacks`): leakage goes
  back to data preparation, and the flagged columns are added to `feature_plan.drop` through
  `rollback.json`; a result below the baseline goes back to modeling. A second No-Go deploys the best
  model so far and leaves G5 `failed`. Gates reset by a rollback show `pending` with reason `rollback: …`.
- Only hard findings block a run: a failed fixed check, or one column that predicts the target
  alone with out-of-fold accuracy ≥ 0.99. A column holding ≥ 60 % of the single-column signal and LLM
  review findings are only `suspect`. Runtime and token overruns are reported but never block, because
  a rollback would spend more of both.
- Gotcha: a modeling rollback reruns with the same seed, so it usually gives the same result and
  ships after the second No-Go. The rollback is meant to fix leakage.
- `decision.context` reads the #30 fields of `cv_report.json` (`fpr.macro`, `fold_spread`,
  `weakest_classes`, `baseline_gap`, `robustness`) when they are present; `null` = not measured.

### Phase 6: input check (#33)

`POST /models/{id}/predict` and `POST /models/{id}/predict/batch` check the input against the
run's `schema.py` (copied into the model folder at deployment) before predicting.

- **Errors → 422.** `detail` is `{message, errors[], warnings[]}`. Errors are a missing column, a
  value of the wrong kind (text in a numeric column, a fraction in an integer column, an
  unparseable date) and a missing value in a column that had none in training. Gotcha: the
  OpenAPI spec now shows only this shape for 422, but a malformed request body still gets
  FastAPI's usual `detail[]` list.
- **Warnings → 200** with header `X-Input-Warnings` (JSON list of strings): unseen category values
  and extra columns, which are ignored. The header is absent when there are none. The response
  body is unchanged.
- The CLI (`python -m src.predict`) exits with code 2 and prints the errors to stderr; warnings are
  printed and prediction goes on.
- Gotcha: the id column is part of the schema, so `/predict` rows need it too. Rows that leave out
  inputs are now rejected (before #33 they were filled with missing values).
- Models saved before #33 have no `schema.py` and are not checked.

### Phase 6: model card (#34)

Every deployment writes `outputs/runs/<id>/model_card.md` (contract for #35/#36) and a copy at
`outputs/models/<model_id>/model_card.md`. No endpoint of its own; the download endpoints in #36
serve it. It is written after the submission check, so a run whose submission fails has no card.

- Numbers come from the run artifacts (`task_spec.yaml`, `best_model.json`, `cv_report.json`,
  `decision.json`, `run_state.json`) through `templates/model_card.md` (plain `str.format`). A missing
  field, e.g. FPR or Go / No-Go on a run from before #30/#31, reads `not measured` instead of failing.
- The `model_card` agent in `configs/agents.yaml` writes only the 3-sentence summary and the limits
  section (JSON `{summary, limits[]}`); without an LLM, or under `AUTOML_NO_LLM=1`, both come from
  template rules. It shows up in `GET /agents` and as one `decision` event.
- Cost: add `price_input_per_mtok` / `price_output_per_mtok` (USD per million tokens) to an agent or
  to `defaults` in `configs/agents.yaml`. Without them the card says `no price configured`.
- Gotcha: the deployment phase's own runtime is still running when the card is written, so its
  entry under "Runtime per phase" is partial or missing.

### Localization

The UI ships in English and German (`EN | DE` toggle in the header, #43). The API takes the
language for the text it generates for users; every default is `en`, so older clients are unchanged.

- `POST /models/{model_id}/predict`: `lang: "en" | "de"` in the JSON body. With `de` the template
  explanation reads `Vorhersage A mit 90 % Sicherheit (…)` and the LLM is told to answer in German.
- `POST /models/{model_id}/predict/batch?lang=de`: accepted for symmetry; the CSV holds ids and
  labels only, so its content does not change.
- `POST /runs/{id}/summary?lang=de`: German summary, cached as `summary_de.json` next to the
  English `summary.json` (one LLM call per run and language).
- Any other value is a 422.
- Stays English: model card, gate reasons, decision log and agent reasoning, backend error
  messages, the CLI, and ML terms in the UI (Macro-F1, Balanced Accuracy, FPR, CV, Go/No-Go).

Frontend: `frontend/js/i18n.js` exports `t(key, vars)` (`{name}` placeholders; falls back to
English, then to the key), `getLang()` and `setLang()`. The first language is the stored choice
(`localStorage.lang`), else `de` when `navigator.language` starts with `de`, else `en`.
`fmt` in `dom.js` formats numbers and times as `de-DE` or `en-US`. To add a UI string, add the
key to both `frontend/js/locales/en.js` and `de.js` and use `t("screen.key")` (or
`data-i18n="screen.key"` in `index.html`); `tests/test_i18n.py` fails on missing or unmatched keys.

## SSE events

`GET /runs/{id}/events` sends `event: <type>`, `id: <n>`, `data: <Event JSON>`:

| type | when | `data` highlights |
|---|---|---|
| `phase_started` | entering a CRISP-DM phase | — |
| `step` | agent/tool progress | `agent`, `llm` (`fallback` or model name) |
| `decision` | an agent made a choice | `AgentDecision`: `agent`, `title`, `decision`, `rationale[]`, `alternatives[]{option, why_not}`, `inputs`, `source` (`rules` / `llm` / `metrics`), `llm[]{model, system, user, response, tokens}` |
| `gate_pending` | waiting for user (G1/G2) | `gate`, `task_spec` or `cv_strategy` summary |
| `gate_passed` / `gate_failed` | gate decided | `gate`, `hard` |
| `experiment_logged` | one CV experiment done | full `Experiment` |
| `run_completed` | done | `model_id`, `metrics`, `token_usage`, `tokens_by_phase`, `phase_timings` |
| `error` | run failed | — |

The stream **closes** when the run completes, fails or pauses at a gate. After approving,
reconnect (`EventSource` does this automatically and sends `Last-Event-ID`; you can also pass
`?after=<id>`). `GET /runs/{id}/events/log` returns the same events as plain JSON.

## Agent reasoning

Every agent reports its choices as `decision` events (schema `AgentDecision` in
`src/schemas/run.py`). Filter `GET /runs/{id}/events/log` by `type == "decision"` to rebuild
the reasoning trail. LLM prompts and responses are clipped at 4,000 characters each. During a
run they contain column names and profile statistics, never raw data rows. Exception: at
prediction time the `translator` agent sends the predicted label plus the row's values for the
top 3 input columns.

## LLM providers

`configs/agents.yaml` sets base URL, model and key env var **per agent**; any OpenAI-compatible
endpoint works (OpenAI, OpenRouter, Anthropic compat layer, Ollama, vLLM).
Machine-specific settings go in `configs/agents.local.yaml` (gitignored, same shape, merged
over `agents.yaml`). Start from the templates:

```bash
cp configs/agents.local.example.yaml configs/agents.local.yaml   # models per agent
cp .env.example .env                                             # API keys (gitignored)
```

Keys are read from real environment variables first, then from `.env`. The yaml only names
the variable (`api_key_env`), so no key ends up in a config file. Restart the server after
changing either file. Minimal example for a local Ollama model:

```yaml
defaults:
  base_url: http://localhost:11434/v1
  model: qwen3.5:9b
  api_key_env: null
  timeout_s: 120
  reasoning_effort: none   # reasoning models otherwise spend the whole token budget thinking
```

Gotcha: without `reasoning_effort: none`, qwen3.x returns an empty answer and the agent falls
back to rules (visible as `llm: error` in the log).

There is no `profiler` agent to configure: Phase 2 never calls an LLM. An old `profiler:` entry
in `agents.local.yaml` is ignored.

`GET /agents` shows which agents are live (`mode: "llm"`) or on fallback.

## Storage

Everything lives under `outputs/` (gitignored): `datasets/<id>/`, `runs/<id>/`
(`task_spec.yaml`, `profile.json`, `feature_plan.json`, `folds.json`, `experiments.jsonl`,
`cv_report.json`, `evaluation_report.md`, `submission.csv`, `project/`, `project.zip`, `events.jsonl`), `models/<id>/`.
Override with `AUTOML_OUTPUTS_DIR`.
