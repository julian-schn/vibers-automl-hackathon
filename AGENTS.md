# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, Copilot, etc.) working in this
repository. Several people and several agents work here at the same time. Everything below
exists to keep that from turning into merge conflicts and lost work.

Project: **Retail Replenishment Contact Routing**, 16-class tabular classification.
Read `README.md`, `docs/problem_brief.md` and `docs/data_dictionary.md` before touching code.

---

## 1. Session start checklist (do this every time, before any edit)

1. **Ask the user to enable auto-fetch** if they have not confirmed it in this session:
   > "Please enable git auto-fetch in your editor (VS Code: `"git.autofetch": true`,
   > JetBrains: *Settings → Version Control → Git → Auto-update*), so you see teammates'
   > pushes as they happen. Is it on?"
2. Run `git fetch --all --prune` yourself regardless, and report anything new on
   `origin/main` or on branches touching the same files.
3. Run `git status -sb`. If the current branch is `main`, **stop and ask the user** which
   feature branch to create or switch to (see section 2). Never edit on `main`.
4. If the feature branch is behind `origin/main`, ask the user before rebasing:
   `git rebase origin/main`.
5. Ask which **CRISP-DM phase** (section 3) the task belongs to, unless it is obvious.

## 2. Branching and git workflow

- **Feature branches only.** `main` is protected by convention: no direct commits, no force pushes.
- Branch name: `<phase>/<short-description>`, lowercase, hyphenated. Phases:
  `bu` (business understanding), `du` (data understanding), `dp` (data preparation),
  `mod` (modeling), `eval` (evaluation), `dep` (deployment), plus `chore/`, `fix/`, `docs/`.
  Examples: `du/missingness-profile`, `dp/date-interval-features`, `mod/lightgbm-class-weights`.
- One branch per task, one owner per branch. Do not commit to someone else's branch
  without them saying so.
- **Conventional commits**: `type(scope): subject`, imperative, lowercase, no trailing period.
  Scope = CRISP-DM phase or module, e.g. `feat(dp): add lead-time features`.
- Commit small and often. Push the branch after each meaningful commit so others can see it.
- Merge to `main` via pull request only. Before opening a PR:
  `git fetch && git rebase origin/main`, rerun the evaluation (section 5), paste the metrics
  into the PR description.
- Never commit: `data/*.csv` changes, large model binaries, `.env`, credentials, notebook
  outputs with full data dumps. Generated artifacts go in `outputs/` (gitignored).

## 3. CRISP-DM structure

Work is organised by CRISP-DM phase. Each phase has a home in the repo and a definition of done.
Create folders as they are first needed.

| Phase | Folder | Definition of done |
| --- | --- | --- |
| 1. Business Understanding | `docs/` | Success criteria written down: Macro-F1 (primary), Balanced Accuracy, beat both baselines |
| 2. Data Understanding | `notebooks/01_*`, `reports/data/` | Profile of types, missingness, cardinality, class balance, near-constant columns |
| 3. Data Preparation | `src/features/` | Reusable, tested transforms (sklearn `Pipeline`/`ColumnTransformer`), fit on train only |
| 4. Modeling | `src/models/` | Model + params reproducible from one command, seeded, CPU-only |
| 5. Evaluation | `src/evaluation/`, `reports/experiments.md` | Scores via `baseline/evaluate.py` on a fixed CV split, logged in the experiment log |
| 6. Deployment | `src/predict.py` | One command produces a valid `submission.csv` (15,944 rows, `row_id,contact`) |

Rules:
- State the phase in the branch name, commit scope and PR title.
- Going back a phase is normal (CRISP-DM is iterative). Say so in the PR when it happens.
- Notebooks are for exploration. Anything reused moves into `src/` with a test.

## 4. Data and leakage rules

- `data/train.csv` and `data/test_features.csv` are read-only. Never overwrite them.
- Fit every transform (encoders, imputers, scalers, target encoding) **inside** the CV fold.
  Never on the full train set before splitting, never on test.
- The split is group-aware: related SKU-wave records must stay together. Use
  `StratifiedGroupKFold` grouped on `assortment_wave_id` unless the team agrees otherwise.
- Missingness is signal here: add missing-indicator features before imputing.
- Use a fixed seed (`42`) everywhere randomness exists.

## 5. Evaluation contract

- Primary metric is **Macro-F1**, never accuracy. Report Macro-F1, Balanced Accuracy,
  Weighted-F1 for every experiment.
- Score with `baseline/evaluate.py`, do not reimplement the metrics.
- Append one row per experiment to `reports/experiments.md`:
  `date | author | branch | model | CV Macro-F1 | Bal. Acc | notes`.
- A PR that changes modeling or features must show its score next to the current best on `main`.

## 6. Collaboration etiquette for agents

- Before editing a shared file (`src/features/*`, `src/predict.py`, `requirements.txt`),
  check `git log origin/main -3 -- <file>` and open branches for recent changes. If someone
  else is mid-change, tell the user instead of editing.
- Add dependencies to `requirements.txt` with a pinned version, in their own commit.
- Do not reformat files you did not otherwise change; it creates conflicts for everyone.
- When finishing a session, tell the user: current branch, what is committed, what is
  pushed, and what is still uncommitted.
