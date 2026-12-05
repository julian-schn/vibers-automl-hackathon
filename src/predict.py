"""Inference service + CLI: model_id + rows/CSV -> labels, confidence, explanation.

CLI: python -m src.predict --model-id mdl_xxx --input data/test_features.csv --out outputs/submission.csv
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import store
from src.agents.base import AgentContext
from src.agents.translator import explain
from src.models.weights import predict_labels, weight_vector, weighted_argmax
from src.schemas.prediction import ClassScore, Prediction, PredictResponse

MAX_LLM_EXPLANATIONS = 20  # per request, to bound token cost


@lru_cache(maxsize=8)
def load_model(model_id: str) -> tuple[Any, dict]:
    mdir = store.model_dir(model_id)
    if not (mdir / "model.joblib").exists():
        raise FileNotFoundError(model_id)
    return joblib.load(mdir / "model.joblib"), store.read_json(mdir / "meta.json")


def _frame(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    for c in meta["input_columns"]:
        if c not in df.columns:
            df[c] = np.nan  # missing inputs are allowed; the model treats them as missing
    return df[meta["input_columns"]]


def predict_rows(model_id: str, rows: list[dict[str, Any]], top_k: int = 3, explain_: bool = True,
                 ctx: AgentContext | None = None) -> PredictResponse:
    model, meta = load_model(model_id)
    ctx = ctx or AgentContext()
    df = pd.DataFrame(rows)
    proba = model.predict_proba(_frame(df.copy(), meta))
    classes = list(model.classes_)
    # label = argmax(p · w) with the per-class weight vector (#16); confidence and top_k stay unweighted
    labels = weighted_argmax(proba, weight_vector(classes, meta.get("class_weights")))
    id_col = meta.get("id_column")
    preds = []
    for i, p in enumerate(proba):
        order = np.argsort(p)[::-1][:top_k]
        top = [ClassScore(label=classes[j], probability=round(float(p[j]), 4)) for j in order]
        label, conf = classes[labels[i]], round(float(p[labels[i]]), 4)
        text = None
        if explain_:
            drivers = [(c, rows[i].get(c)) for c in meta["drivers"][:3]]
            runner = next(((t.label, t.probability) for t in top if t.label != label), None)
            text = explain(label, conf, runner, drivers, ctx, use_llm=i < MAX_LLM_EXPLANATIONS)
        preds.append(Prediction(
            row_id=str(rows[i][id_col]) if id_col and id_col in rows[i] else None,
            label=label, confidence=conf, top_k=top, explanation=text,
        ))
    return PredictResponse(model_id=model_id, predictions=preds)


def predict_frame(model_id: str, df: pd.DataFrame) -> pd.DataFrame:
    model, meta = load_model(model_id)
    id_col = meta.get("id_column") or "row_id"
    ids = df[id_col] if id_col in df else pd.Series(range(len(df)), name=id_col)
    labels = predict_labels(model, _frame(df.copy(), meta), meta.get("class_weights"))
    return pd.DataFrame({id_col: ids, meta["target"]: labels})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/submission.csv"))
    a = ap.parse_args()
    sub = predict_frame(a.model_id, pd.read_csv(a.input, low_memory=False))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.out, index=False)
    print(f"wrote {len(sub):,} rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
