# Experiment log

CV = StratifiedGroupKFold on `assortment_wave_id`, seed 42, scored with `baseline/evaluate.py` on OOF predictions.

| date | author | branch | model | CV Macro-F1 | Bal. Acc | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | DecisionTree depth 20 (reference baseline) | 0.4338 | – | same 5 grouped folds |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM balanced, 400 trees, lr 0.1, date intervals + missing flags | 0.5613 | 0.5895 | `run_pipeline.py --preset full`, 314 s; weighted-F1 0.8428 |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM, no class weight | 0.1066 | – | suspect: likely divergence at lr 0.1, needs investigation |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM balanced, no date intervals | 0.1276 | – | suspect: same as above |

From here on the main CV is StratifiedKFold (5 folds, seed 42) per AGENTS.md section 4 (team decision 2026-12-05). Rows above used StratifiedGroupKFold on `assortment_wave_id` and are not comparable.

| date | author | branch | model | CV Macro-F1 | Bal. Acc | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-05 | julian-schn | eval/stratified-main-split | DecisionTree depth 20 (reference baseline) | 0.9247 | 0.9111 | same 5 stratified folds |
| 2026-12-05 | julian-schn | eval/stratified-main-split | LightGBM balanced, 400 trees, lr 0.1, date intervals + missing flags | **0.9690** | 0.9652 | ± 0.0072 across folds; weighted-F1 0.9962; weakest class CONTACT_03 (F1 0.82); `run_pipeline.py --preset full`, 420 s total |
| 2026-12-05 | julian-schn | eval/stratified-main-split | same LightGBM, robustness check on grouped folds (`assortment_wave_id`) | 0.5613 | 0.5895 | drop of 0.41 shows how much the model leans on waves seen in training |
| 2026-12-05 | julian-schn | eval/stratified-main-split | LightGBM, no class weight | 0.1692 | 0.1695 | still suspect (likely divergence at lr 0.1), see open issue |
| 2026-12-05 | julian-schn | eval/stratified-main-split | LightGBM balanced, no date intervals | 0.1425 | 0.3118 | still suspect: fold std 0.38 |
| 2026-12-05 | dreeeez | bu/run-state-budget-tokens | LightGBM balanced, 400 trees (unchanged config), with hard budget + per-phase tracking | 0.9692 | 0.9656 | best on main 0.9690: no score change; `run_pipeline.py --preset full`, 356 s compute (modeling 331 s, deployment 24 s), 0 LLM tokens (`AUTOML_NO_LLM`), budget not hit |
| 2026-12-05 | julian-schn | dp/feature-generators | LightGBM balanced + equality flags + frequency encoding, only ids/constants dropped | 0.9413 (quick) | 0.9392 (quick) | quick preset (20k sample, 3 folds, 100 trees) A/B vs main on the same preset: 0.9294 / 0.9192 → +0.012 Macro-F1; full preset skipped for time |
| 2026-12-05 | dreeeez | bu/requirements-agent-catalog | LightGBM balanced, 400 trees (unchanged config), requirements agent with docs + model prefilter | 0.9692 | 0.9656 | best on main 0.9692: no score change (Phase 4 does not use candidate_models yet, see #15); `run_pipeline.py --preset full`, 349 s compute; 4 candidates, no constraints; rerun of #8 on the rebased branch also 0.9692 |
| 2026-12-05 | julian-schn | dp/linear-pipeline | LogisticRegression (balanced, max_iter 500) on the new `linear` variant: generators + median imputer w/ indicators + scaler, one-hot ≤ 15 levels, TargetEncoder above | 0.8492 | 0.9574 | best on main 0.9690 (LightGBM, `tree` variant, unchanged); same 5 stratified folds (seed 42) via own script, 19.5 s; weighted-F1 0.9698; LightGBM path untouched, full preset skipped for time |
| 2026-12-05 | julian-schn | mod/baselines-screening | Dummy most_frequent (baseline) | 0.0499 (quick) | 0.0625 (quick) | quick preset (20k sample, 3 stratified folds); same folds as every candidate below |
| 2026-12-05 | julian-schn | mod/baselines-screening | DecisionTree from the brief (baseline, G4 bar) | 0.8586 (quick) | 0.8745 (quick) | quick preset, same folds |
| 2026-12-05 | julian-schn | mod/baselines-screening | LogisticRegression balanced, `linear` variant (screening) | 0.8518 (quick) | 0.9357 (quick) | 2.3 s; below DecisionTree on Macro-F1, logged |
| 2026-12-05 | julian-schn | mod/baselines-screening | LightGBM balanced, 100 trees, `max_delta_step` 10 (screening winner, deployed) | **0.9426 (quick)** | 0.9397 (quick) | 31.6 s; main on the same preset 0.9413; folds 0.945 / 0.940 / 0.944; full preset skipped for time |
| 2026-12-05 | julian-schn | mod/baselines-screening | ExtraTrees balanced, 100 trees, `linear` variant (screening, top 2) | 0.9085 (quick) | 0.9209 (quick) | 2.0 s |
| 2026-12-05 | julian-schn | mod/baselines-screening | CatBoost 1.2.10 SqrtBalanced, 100 iterations, native categoricals (screening) | 0.9028 (quick) | 0.9178 (quick) | 89.6 s for 3 folds with 16 classes; slow models start only with ≥ 50 % of the time budget left |
| 2026-12-05 | julian-schn | mod/baselines-screening | LightGBM, no class weight, with `max_delta_step` 10 (divergence check) | 0.9329 (quick) | – | was 0.1751 (quick) without the cap: leaf outputs up to 1e5 from near-zero hessians; balanced default with the cap 0.9426 |
| 2026-12-05 | dreeeez | dep/project-packager | unchanged model (deployment only: project template + packager) | – | – | no model or feature change; full run skipped by team decision; `pytest -q` 122 passed incl. generated project's own 5 tests in a subprocess |
