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
    # added with the Phase 4 screening (#15); optional so older experiments.jsonl files still load
    model: str | None = Field(None, description="catalog model name, or dummy / decision_tree for baselines")
    variant: str | None = Field(None, description="pipeline variant: tree | linear | baseline")
    kind: str = Field("candidate", description="baseline | candidate | tuning | ensemble")
    fold_macro_f1: list[float] = Field(default_factory=list, description="Macro-F1 per CV fold")
    tokens: int = Field(0, description="LLM tokens spent on this experiment (0 without an LLM step)")


class CVReport(BaseModel):
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    labels: list[str]
    confusion_matrix: list[list[int]] = Field(description="rows = true, cols = predicted, order = labels")
    baseline: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict)
    robustness: dict[str, Any] | None = Field(
        None, description="best config re-scored on grouped folds: {group_column, n_splits, metrics}")
    fpr: dict[str, Any] | None = Field(
        None, description="false positive rate FP/(FP+TN): {per_class: {label: fpr}, macro}")
    fold_spread: dict[str, float] | None = Field(None, description="Macro-F1 over CV folds: {mean, std, min, max}")
    weakest_classes: list[dict[str, Any]] = Field(
        default_factory=list, description="3 lowest-F1 classes: {label, f1, recall, fpr, support}")
    baseline_gap: dict[str, float] = Field(
        default_factory=dict, description="selected minus DecisionTree baseline, per metric")
    recomputed: dict[str, Any] | None = Field(
        None, description="validator re-scored the artifacts itself: {matches, max_abs_diff}")
