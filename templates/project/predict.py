"""Predict {{target}} for new rows with the model from AutoML run {{run_id}}.

    python predict.py --input new_rows.csv --out predictions.csv
    python predict.py --input new_rows.csv --out predictions.csv --no-check   # skip the schema check

Output: one row per input row, columns ``{{id_column}},{{target}}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the bundled src/ modules are needed to unpickle the model


def load():
    meta = json.loads((HERE / "model" / "meta.json").read_text())
    return joblib.load(HERE / "model" / "model.joblib"), meta


def check(df: pd.DataFrame) -> None:
    """Validate against the run's pandera schema (missing columns, wrong kinds); unknown categories only warn."""
    if (HERE / "schema.py").exists():
        from schema import validate
        validate(df)


def predict(df: pd.DataFrame, model=None, meta=None) -> pd.DataFrame:
    if model is None:
        model, meta = load()
    X = df.copy()
    for c in meta["input_columns"]:
        if c not in X.columns:
            X[c] = np.nan  # missing inputs are treated as missing values, like in training
    proba = model.predict_proba(X[meta["input_columns"]])
    classes = [str(c) for c in model.classes_]
    w = meta.get("class_weights")
    if w:  # labels = argmax(p * w): the per-class weight vector chosen in cross-validation
        proba = proba * np.array([float(w.get(c, 1.0)) for c in classes])
    id_col = meta.get("id_column") or "row_id"
    ids = df[id_col] if id_col in df.columns else pd.Series(range(len(df)), name=id_col)
    return pd.DataFrame({id_col: ids.to_numpy(), meta["target"]: np.array(classes)[proba.argmax(1)]})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="CSV with the feature columns")
    ap.add_argument("--out", type=Path, default=Path("predictions.csv"))
    ap.add_argument("--no-check", action="store_true", help="skip the schema check")
    a = ap.parse_args()
    df = pd.read_csv(a.input, low_memory=False)
    if not a.no_check:
        check(df)
    out = predict(df)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out):,} rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
