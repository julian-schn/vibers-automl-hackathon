# {{target}} classifier (AutoML run {{run_id}})

A self-contained project with the final model of run `{{run_id}}`. It predicts **{{target}}**
({{n_classes}} classes) from {{n_inputs}} input columns.

| | |
|---|---|
| Model | {{model_name}} |
| CV Macro-F1 | {{macro_f1}} |
| CV Balanced accuracy | {{balanced_accuracy}} |
| Trained on | {{trained_rows}} rows, {{created_at}} |

`model_card.md` (if present) has the full evaluation: per-class scores, false positive rates, limits.

## Use

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python predict.py --input new_rows.csv --out predictions.csv
pytest -q          # smoke, schema, format and reproducibility tests
```

`predict.py` checks the input against `schema.py` first (missing columns or wrong value kinds fail,
unknown categories only warn); `--no-check` skips that. Output columns: `{{id_column}},{{target}}`.

## Contents

- `predict.py`: CLI and `predict(df)` function
- `model/model.joblib`, `model/meta.json`: fitted pipeline (preprocessing + model) and its metadata
- `schema.py`: pandera schema of the input columns
- `src/`: the AutoML modules the pickled pipeline needs, nothing else
- `tests/`: fixed tests; `sample_input.csv` and `sample_expected.csv` come from the training run
