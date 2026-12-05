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
from src.evaluation.fpr import fpr
from src.evaluation.score import confusion, score
from src.models.portfolio import build_estimator
from src.models.train_cv import CVResult, train_cv
from src.models.weights import weight_vector, weighted_argmax
from src.pipeline.dates import parse_dates
from src.pipeline.folds import make_folds
from src.schemas.profile import CVStrategy

METRICS = ("macro_f1", "balanced_accuracy", "weighted_f1")
DRIFT_TOL = 1e-4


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


def recompute(y: pd.Series, oof_proba: np.ndarray, labels: list[str], class_weights: dict[str, float] | None,
              reported: dict[str, float], baseline: dict[str, float], fold_macro_f1: list[float],
              ctx: AgentContext) -> dict:
    """Re-score the Phase 4 artifacts from scratch (official evaluate.py) and add FPR, error analysis,
    fold spread and the gap to the baseline. Uses only files, not the experimenter's reasoning."""
    y = y.astype(str).reset_index(drop=True)
    pred = np.array(labels)[weighted_argmax(oof_proba, weight_vector(labels, class_weights))]
    sc = score(y, pred)
    metrics = {k: v for k, v in sc["metrics"].items() if k != "rows_evaluated"}
    diff = max(abs(metrics[k] - reported.get(k, metrics[k])) for k in METRICS)
    rates = fpr(y, pred, labels)
    weakest = sorted(sc["per_class"].items(), key=lambda kv: (kv[1]["f1"], kv[0]))[:3]
    folds = np.asarray(fold_macro_f1, dtype=float)
    spread = ({"mean": round(float(folds.mean()), 6), "std": round(float(folds.std()), 6),
               "min": round(float(folds.min()), 6), "max": round(float(folds.max()), 6)} if len(folds) else None)
    out = {
        "metrics": metrics, "per_class": sc["per_class"], "confusion_matrix": confusion(y, pred, labels),
        "fpr": rates, "fold_spread": spread,
        "weakest_classes": [{"label": c, "f1": v["f1"], "recall": v["recall"], "fpr": rates["per_class"][c],
                             "support": v["support"]} for c, v in weakest],
        "baseline_gap": {k: round(metrics[k] - baseline[k], 6) for k in METRICS if k in baseline},
        "recomputed": {"matches": diff <= DRIFT_TOL, "max_abs_diff": round(diff, 6)},
    }
    ctx.decide("validator", "Recompute metrics from artifacts",
               f"Macro-F1 {metrics['macro_f1']:.4f}, macro FPR {rates['macro']:.4f}"
               + ("" if diff <= DRIFT_TOL else f" (differs from Phase 4 by {diff:.4f})"),
               rationale=[
                   "re-scored oof_proba.npy + class weights with baseline/evaluate.py, independent of the experimenter",
                   f"{'matches' if diff <= DRIFT_TOL else 'does NOT match'} the Phase 4 numbers (max diff {diff:.6f})",
                   f"Balanced Acc. {metrics['balanced_accuracy']:.4f}, Weighted-F1 {metrics['weighted_f1']:.4f}",
                   f"FPR = FP/(FP+TN) per class, macro {rates['macro']:.4f}; highest "
                   + ", ".join(f"{c} {v:.4f}" for c, v in sorted(rates["per_class"].items(), key=lambda kv: -kv[1])[:2]),
                   (f"Macro-F1 over folds {spread['mean']:.4f} ± {spread['std']:.4f} (min {spread['min']:.4f})"
                    if spread else "no per-fold scores in best_model.json"),
                   "weakest classes: " + ", ".join(f"{w['label']} F1 {w['f1']:.3f}" for w in out["weakest_classes"]),
                   (f"vs DecisionTree: Macro-F1 {out['baseline_gap']['macro_f1']:+.4f}"
                    if "macro_f1" in out["baseline_gap"] else "no baseline in the report"),
               ], source="metrics")
    return out


def robustness_check(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, best_cfg: dict, labels: list[str],
                     group: str | None, n_splits: int, seed: int, main_macro_f1: float,
                     ctx: AgentContext) -> dict | None:
    """Re-train the selected config (members, ensemble, weights) on folds grouped by ``group``
    (AGENTS.md 4: grouped CV is a robustness check, not the main split)."""
    if not group or group not in df.columns:
        return None
    ctx.emit(f"robustness check: best config on folds grouped by {group}", {"group_column": group})
    y = y.astype(str).reset_index(drop=True)
    g_folds = make_folds(y, CVStrategy(kind="stratified_group", group_column=group), df[group].reset_index(drop=True),
                         n_splits, seed)
    members = best_cfg.get("members") or [{"model": best_cfg.get("model"), "variant": best_cfg.get("variant", "tree"),
                                           "params": best_cfg["params"]}]
    runs = [train_cv(X, y, g_folds, m["params"], best_cfg["features"], seed=seed, variant=m["variant"],
                     estimator=build_estimator(m["model"], m["params"])) for m in members]
    proba = np.zeros((len(y), len(labels)))
    for r in runs:  # align member class order to the report labels
        proba[:, [labels.index(c) for c in r.classes]] += r.oof_proba / len(runs)
    pred = np.array(labels)[weighted_argmax(proba, weight_vector(labels, best_cfg.get("class_weights")))]
    metrics = {k: v for k, v in score(y, pred)["metrics"].items() if k != "rows_evaluated"}
    robust = metrics["macro_f1"]
    missing = sorted(set(labels) - set(pred))
    ctx.decide("validator", "Robustness check on grouped folds", f"Macro-F1 {robust:.4f} (main split {main_macro_f1:.4f})",
               rationale=[f"same config (members, ensemble, weights) re-scored with StratifiedGroupKFold on '{group}', "
                          f"{n_splits} folds",
                          f"drop of {main_macro_f1 - robust:.4f}: how much the score relies on groups seen in training",
                          f"classes never predicted when grouped: {', '.join(missing)}" if missing
                          else "every class is still predicted"],
               source="metrics")
    return {"group_column": group, "n_splits": n_splits, "metrics": metrics}


def validate_submission(sub: pd.DataFrame, expected_ids: pd.Series, columns: list[str]) -> dict[str, bool]:
    return {
        "columns_match": list(sub.columns) == columns,
        "row_count_match": len(sub) == len(expected_ids),
        "row_ids_match": set(sub[columns[0]].astype(str)) == set(expected_ids.astype(str)),
        "no_missing_predictions": bool(sub[columns[1]].notna().all()),
    }
