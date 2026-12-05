"""Scoring through the official baseline/evaluate.py (metrics are never reimplemented)."""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import ROOT


@lru_cache
def _official():
    spec = importlib.util.spec_from_file_location("official_evaluate", ROOT / "baseline" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(y_true: pd.Series, y_pred, row_ids: pd.Series | None = None) -> dict:
    """Return {"metrics": {...}, "per_class": {...}} from the official evaluator."""
    ids = [str(i) for i in (row_ids if row_ids is not None else range(len(y_true)))]
    true_map = dict(zip(ids, map(str, y_true)))
    pred_map = dict(zip(ids, map(str, y_pred)))
    return _official().evaluate_predictions(true_map, pred_map)


def confusion(y_true, y_pred, labels: list[str]) -> list[list[int]]:
    return confusion_matrix(list(map(str, y_true)), list(map(str, y_pred)), labels=labels).tolist()
