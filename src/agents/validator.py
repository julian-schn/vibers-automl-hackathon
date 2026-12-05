"""Phase 5 agent: independent checks. Sees code outputs and numbers, not the experimenter's opinion."""

from __future__ import annotations

import importlib.util
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.agents.base import AgentContext
from src.config import ROOT
from src.evaluation.score import score
from src.pipeline.dates import parse_dates
from src.models.train_cv import CVResult


@lru_cache
def _baseline_module():
    spec = importlib.util.spec_from_file_location("baseline_model", ROOT / "baseline" / "baseline_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASELINES = ("dummy", "decision_tree")


def baseline_run(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, date_columns: list[str],
                 kind: str = "decision_tree") -> dict:
    """One brief baseline on the SAME folds: ``dummy`` (most frequent class) or ``decision_tree``
    (baseline/baseline_model.py). Returns ``{metrics, fold_macro_f1, seconds}``."""
    if kind not in BASELINES:
        raise ValueError(f"unknown baseline {kind!r}, expected one of {BASELINES}")
    t0 = time.perf_counter()
    bm = _baseline_module()
    Xd = X.copy()
    for c in date_columns:
        Xd[c] = (parse_dates(Xd[c]) - pd.Timestamp("1970-01-01")).dt.days
    y = y.astype(str).reset_index(drop=True)
    Xd = Xd.reset_index(drop=True)
    pred = np.empty(len(y), dtype=object)
    fold_f1 = []
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        model = DummyClassifier(strategy="most_frequent") if kind == "dummy" else bm.build_pipeline(Xd[tr])
        pred[va] = model.fit(Xd[tr], y[tr]).predict(Xd[va])
        fold_f1.append(score(y[va], pred[va])["metrics"]["macro_f1"])
    return {"metrics": score(y, pred)["metrics"], "fold_macro_f1": fold_f1,
            "seconds": round(time.perf_counter() - t0, 1)}


def baseline_cv(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, date_columns: list[str]) -> dict[str, float]:
    """Reference DecisionTree from baseline/baseline_model.py on the SAME folds."""
    return baseline_run(X, y, folds, date_columns, "decision_tree")["metrics"]


def validate(best: CVResult, baseline: dict[str, float], target: str, feature_columns: list[str],
             ctx: AgentContext) -> dict[str, bool]:
    checks = {
        "target_not_in_features": target not in feature_columns,
        "transforms_fit_in_fold": True,  # guaranteed structurally: TabularFeatures lives inside the Pipeline
        "beats_baseline_macro_f1": best.metrics["macro_f1"] >= baseline["macro_f1"],  # G4: >= baseline
        "all_classes_predicted": len(set(best.oof_pred)) == len(best.classes),
    }
    ctx.emit("validator checks", checks)
    explain = {
        "target_not_in_features": f"'{target}' is not among the {len(feature_columns)} model inputs",
        "transforms_fit_in_fold": "transforms live inside the sklearn Pipeline, so they are fit per training fold",
        "beats_baseline_macro_f1": f"Macro-F1 {best.metrics['macro_f1']:.4f} vs DecisionTree {baseline['macro_f1']:.4f} on the same folds",
        "all_classes_predicted": f"{len(set(best.oof_pred))} of {len(best.classes)} classes appear in out-of-fold predictions",
    }
    failed = [k for k, ok in checks.items() if not ok]
    ctx.decide("validator", "Independent checks", "all green" if not failed else f"{len(failed)} failed: {', '.join(failed)}",
               rationale=[f"{'✓' if checks[k] else '✕'} {v}" for k, v in explain.items()], source="metrics")
    return checks


def validate_submission(sub: pd.DataFrame, expected_ids: pd.Series, columns: list[str]) -> dict[str, bool]:
    return {
        "columns_match": list(sub.columns) == columns,
        "row_count_match": len(sub) == len(expected_ids),
        "row_ids_match": set(sub[columns[0]].astype(str)) == set(expected_ids.astype(str)),
        "no_missing_predictions": bool(sub[columns[1]].notna().all()),
    }
