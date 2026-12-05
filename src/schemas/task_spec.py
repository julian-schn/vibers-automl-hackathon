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
    open_questions: list[str] = Field(default_factory=list)
    source: Literal["llm", "rules", "user"] = "rules"
