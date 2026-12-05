"""Phase 4 agent: budget-bounded experiment loop on fixed folds; keep only improvements.

Candidate generation is a fixed list for now. An LLM step can replace ``_candidates``
later by reading experiments.jsonl and proposing the next config.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import AgentContext
from src.models.train_cv import CVResult, train_cv
from src.schemas.experiment import Experiment

CANDIDATES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("lgbm_balanced", {}, {}),
    ("lgbm_no_class_weight", {"class_weight": None}, {}),
    ("lgbm_no_date_intervals", {}, {"date_intervals": False}),
]


def _describe(params: dict[str, Any], feats: dict[str, Any]) -> str:
    parts = [f"{k}={v}" for k, v in params.items()] + [f"{k}={v}" for k, v in feats.items()]
    return "LightGBM defaults (balanced class weights, date intervals on)" if not parts else ", ".join(parts)


def run_experiments(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, features: dict[str, Any],
                    preset: dict[str, Any], ctx: AgentContext,
                    on_experiment: Callable[[Experiment], None]) -> tuple[CVResult, list[Experiment]]:
    best: CVResult | None = None
    log: list[Experiment] = []
    planned = CANDIDATES[: preset["candidates"]]
    ctx.decide("experimenter", "Plan experiments",
               f"run {len(planned)} of {len(CANDIDATES)} candidates on {len(set(folds))} fixed folds",
               rationale=[f"budget preset allows {preset['candidates']} candidate(s), {preset['n_estimators']} trees each",
                          "all candidates share the same folds, so scores are directly comparable",
                          "a candidate is kept only if it beats the best Macro-F1 so far"]
               + [f"#{i + 1} {n}: {_describe(p, f)}" for i, (n, p, f) in enumerate(planned)],
               alternatives=[(n, "outside the budget for this preset") for n, _, _ in CANDIDATES[len(planned):]],
               source="rules")
    for i, (name, params, feat_override) in enumerate(planned):
        if best is not None and ctx.over_time():
            ctx.decide("orchestrator", "Time budget: stop experiments", f"skip {len(planned) - i} remaining experiment(s)",
                       rationale=[ctx.time_note(), f"best so far: Macro-F1 {best.metrics['macro_f1']:.4f}",
                                  "hard budget: keep and deploy the best model found so far"],
                       alternatives=[(n, "time budget exhausted") for n, _, _ in planned[i:]], source="rules")
            break
        params = {"n_estimators": preset["n_estimators"], **params}
        feats = {**features, **feat_override}
        ctx.emit(f"experiment {i + 1}: {name}", {"params": params})
        res = train_cv(X, y, folds, params, feats, seed=ctx.seed)
        kept = best is None or res.metrics["macro_f1"] > best.metrics["macro_f1"]
        exp = Experiment(
            id=i + 1, name=name, params={**params, **{f"feat_{k}": v for k, v in feat_override.items()}},
            macro_f1=res.metrics["macro_f1"], balanced_accuracy=res.metrics["balanced_accuracy"],
            weighted_f1=res.metrics["weighted_f1"], fold_macro_f1_std=round(float(np.std(res.fold_macro_f1)), 4),
            seconds=res.seconds, kept=kept,
        )
        log.append(exp)
        on_experiment(exp)
        prev = best.metrics["macro_f1"] if best is not None else None
        ctx.decide("experimenter", f"Keep or discard #{i + 1} {name}", "keep" if kept else "discard",
                   rationale=[f"Macro-F1 {exp.macro_f1:.4f} ± {exp.fold_macro_f1_std:.4f} across folds, {exp.seconds}s",
                              "first candidate becomes the reference" if prev is None
                              else f"{'beats' if kept else 'does not beat'} best so far ({prev:.4f})"],
                   source="metrics")
        if kept:
            best = res
    assert best is not None
    return best, log
