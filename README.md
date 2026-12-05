# Retail Replenishment Contact Routing — Hackathon Dataset Package

This package contains an artificially generated tabular dataset designed to reflect realistic enterprise retail supply-chain data, together with the business brief, data dictionary, and CPU-friendly evaluation baseline for the **Retail Replenishment Contact Routing** multi-class classification challenge.

## Team Links

| What | Where |
| --- | --- |
| Workflow plan (live Excalidraw, editable by everyone with the link) | [Open in Excalidraw](https://excalidraw.com/#room=5591f753b73e8e5b6912,R2BUJPkTOLGupI40SXoqqw) |
| Workflow plan (file snapshot) | [docs/workflow_plan.excalidraw](./docs/workflow_plan.excalidraw) |
| Task exploration presentation | [docs/presentations/01_task_exploration.html](./docs/presentations/01_task_exploration.html) |
| Data overview | [reports/data/data_overview.md](./reports/data/data_overview.md) |

## Agentic AutoML prototype

See [Start and demo](./docs/prototype.md) and [Architecture](./docs/architecture.md) for the local AutoML workflow.

## Package Contents

The directory layout below shows all files provided to hackathon teams.

```text
student-package/
├── README.md                  # This quickstart guide
├── data/
│   ├── train.csv              # 64,053 labeled training records (37 features + contact)
│   └── test_features.csv      # 15,944 held-out test records (row_id + 37 features, no labels)
├── docs/
│   ├── problem_brief.md       # Business context, prediction target, and evaluation rules
│   └── data_dictionary.md     # Schema, types, nullability, and descriptions for every column
└── baseline/
    ├── evaluate.py            # Official CLI scoring script (Macro-F1, Balanced Accuracy, Weighted-F1)
    └── baseline_model.py      # Reference CPU baseline (Dummy + Decision Tree) and sample submission generator
```

## Quickstart

Follow the steps below to verify your Python environment and run the reference baseline.

1. Install the minimal Python dependencies (or use your own open-source ML stack such as `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `optuna`, or `mlflow`):

```bash
pip install pandas scikit-learn
```

2. Run the reference baseline script to evaluate a trivial majority-class model and a default `DecisionTreeClassifier` on an internal validation split, and to generate a sample submission file `baseline_predictions.csv`:

```bash
python baseline/baseline_model.py
```

3. Validate a prediction file format and compute metrics on any local validation ground-truth CSV using `evaluate.py`:

```bash
python baseline/evaluate.py --y-true path/to/val_labels.csv --y-pred path/to/val_predictions.csv
```

## Prediction File Format

Your final predictions for [test_features.csv](./data/test_features.csv) must be a UTF-8 CSV with exactly `15,944` rows matching every `row_id` in `test_features.csv` and two columns:

```csv
row_id,contact
TE_000001,CONTACT_09
TE_000002,CONTACT_13
```

## Further Reading

- Read [problem_brief.md](./docs/problem_brief.md) for the full business context, class imbalance profile, and scoring criteria.
- Read [data_dictionary.md](./docs/data_dictionary.md) for detailed descriptions of all 37 input features and the `contact` target.
