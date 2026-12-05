"""Phase 2 output: statistics about the dataset. Agents read this, never raw rows."""

from typing import Literal

from pydantic import BaseModel, Field

ColumnType = Literal["numeric", "binary", "categorical", "date", "text", "id"]
ColumnRole = Literal["feature", "target", "id", "group", "drop"]


class ColumnProfile(BaseModel):
    name: str
    type: ColumnType
    role: ColumnRole = "feature"
    missing_ratio: float
    cardinality: int
    top_value_ratio: float
    mutual_info: float | None = None


class TargetProfile(BaseModel):
    name: str
    n_classes: int
    distribution: dict[str, float]
    imbalance_ratio: float = Field(description="largest / smallest class count")
    metric_reco: str


class Quality(BaseModel):
    near_constant: list[str] = Field(default_factory=list)
    duplicate_columns: list[list[str]] = Field(default_factory=list)
    leakage_suspects: list[str] = Field(default_factory=list)
    drift_auc: float | None = None
    missing_target: int = Field(0, description="rows without a label; excluded from training")


class CVStrategy(BaseModel):
    kind: Literal["stratified", "stratified_group"] = "stratified"
    group_column: str | None = None
    robustness_group_column: str | None = Field(
        None, description="likely grouping key; grouped CV on it is reported next to the main score")
    n_splits: int = 5
    reason: str = ""


class Profile(BaseModel):
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile]
    target: TargetProfile
    quality: Quality
    cv_strategy: CVStrategy
    drop: list[str] = Field(default_factory=list)
    signal_ranking: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)
