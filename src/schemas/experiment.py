"""Phase 4/5 outputs: experiment log entries and the CV report."""

from typing import Any

from pydantic import BaseModel, Field


class Experiment(BaseModel):
    id: int
    name: str
    params: dict[str, Any]
    macro_f1: float
    balanced_accuracy: float
    weighted_f1: float
    fold_macro_f1_std: float
    seconds: float
    kept: bool
    comment: str = ""


class CVReport(BaseModel):
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    labels: list[str]
    confusion_matrix: list[list[int]] = Field(description="rows = true, cols = predicted, order = labels")
    baseline: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict)
    robustness: dict[str, Any] | None = Field(
        None, description="best config re-scored on grouped folds: {group_column, n_splits, metrics}")
