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


def run_experiments(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, features: dict[str, Any],
                    preset: dict[str, Any], ctx: AgentContext,
                    on_experiment: Callable[[Experiment], None]) -> tuple[CVResult, list[Experiment]]:
    best: CVResult | None = None
    log: list[Experiment] = []
    for i, (name, params, feat_override) in enumerate(CANDIDATES[: preset["candidates"]]):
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
        if kept:
            best = res
    assert best is not None
    return best, log
