"""Phase 1 output: structured requirements derived from the user's use-case description."""

from typing import Literal

from pydantic import BaseModel, Field


class Metric(BaseModel):
    primary: str = "macro_f1"
    secondary: list[str] = Field(default_factory=lambda: ["balanced_accuracy", "weighted_f1"])


class OutputSpec(BaseModel):
    format: Literal["csv"] = "csv"
    columns: list[str] = Field(default_factory=list, description="e.g. ['row_id', 'contact']")
    proba: bool = False


class Budget(BaseModel):
    preset: Literal["quick", "full"] = "quick"
    max_minutes: float = 5.0
    max_tokens: int = 50_000
    hardware: Literal["cpu"] = "cpu"


class Constraints(BaseModel):
    """Hard constraints stated by the user; only these remove models in the Phase 1 prefilter."""

    cpu_only: bool = True
    explainable_required: bool = False
    proba_required: bool = False
    fast_inference: bool = False
    requested_models: list[str] = Field(default_factory=list, description="user restricted the search to these")


class ModelChoice(BaseModel):
    name: str
    reason: str


class TaskSpec(BaseModel):
    task_type: Literal["classification", "regression"] = "classification"
    target: str
    id_column: str | None = None
    group_column: str | None = Field(None, description="Rows sharing a value stay in one CV fold")
    metric: Metric = Field(default_factory=Metric)
    success_criterion: str = "beat baseline macro_f1"
    baseline: str = "DecisionTreeClassifier(max_depth=20)"
    output: OutputSpec = Field(default_factory=OutputSpec)
    budget: Budget = Field(default_factory=Budget)
    explainability: bool = True
    constraints: Constraints = Field(default_factory=Constraints)
    candidate_models: list[ModelChoice] = Field(default_factory=list, description="after the prefilter, with reason")
    excluded_models: list[ModelChoice] = Field(default_factory=list, description="removed by a hard constraint")
    open_questions: list[str] = Field(default_factory=list)
    source: Literal["llm", "rules", "user"] = "rules"
