"""Phase 5 outputs of the validator's second half (#31): leakage audit, success criteria, Go / No-Go."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class LeakageFinding(BaseModel):
    source: Literal["fixed_check", "validator_check", "single_feature", "importance_share", "llm_review"]
    feature: str | None = Field(None, description="raw input column or feature name; None for structural checks")
    severity: Literal["hard", "suspect"] = Field(
        description="hard = leakage, forces No-Go; suspect = shown to the user, does not block")
    detail: str


class FeatureSignal(BaseModel):
    feature: str
    oof_accuracy: float = Field(description="accuracy of predicting the target from this column alone, out of fold")
    lift: float = Field(description="oof_accuracy minus the majority-class accuracy (≥ 0)")
    share: float = Field(description="this column's lift / sum of all lifts: a model-free importance share")


class LeakageAudit(BaseModel):
    fixed_checks: dict[str, bool] = Field(default_factory=dict, description="src.features.checks.leakage_checks")
    signals: list[FeatureSignal] = Field(default_factory=list, description="top single-feature signals")
    thresholds: dict[str, float] = Field(default_factory=dict)
    findings: list[LeakageFinding] = Field(default_factory=list)
    review_source: Literal["llm", "fallback"] = "fallback"
    hard_failure: bool = False


class ReviewItem(BaseModel):
    feature: str
    reason: str


class LeakageReview(BaseModel):
    """LLM answer: features whose name / origin suggests they encode the target or post-outcome info."""

    suspects: list[ReviewItem] = Field(default_factory=list, max_length=10)


class Criterion(BaseModel):
    name: Literal["target_metric", "runtime", "tokens"]
    status: Literal["met", "not_met", "not_measured"]
    detail: str


class Decision(BaseModel):
    verdict: Literal["go", "no_go"]
    action: Literal["deploy", "rollback", "ship_best_so_far"] = Field(
        description="deploy on Go; rollback on the first No-Go; ship_best_so_far once the rollback is used")
    reason: str
    rollback_phase: Literal["data_preparation", "modeling"] | None = None
    drop_features: list[str] = Field(default_factory=list, description="columns removed on a leakage rollback")
    criteria: list[Criterion] = Field(default_factory=list)
    leakage_findings: list[LeakageFinding] = Field(default_factory=list)
    context: dict[str, Any] = Field(
        default_factory=dict, description="cv_report fields from #30 (fpr, fold_spread, ...); None = not measured")
    rollbacks_used: int = 0
    source: Literal["rules", "llm"] = "rules"
