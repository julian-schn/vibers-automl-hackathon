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


class Scope(BaseModel):
    """Phase 2 step 0: does the data fit the budget, or does training use a stratified sample?"""
    rows_total: int
    rows_labelled: int
    rows_used: int = Field(description="approximate rows used for training (sampling keeps rare classes whole)")
    memory_mb: float
    max_rows: int | None = None
    max_memory_mb: float | None = None
    sampled: bool = False
    reason: str = ""


class DropCandidate(BaseModel):
    """Marked in Phase 2, removed (or not) by Phase 3."""
    column: str
    reason: Literal["constant", "near_constant", "identical", "id"]
    detail: str = ""


class Duplicates(BaseModel):
    """Exact duplicate rows over the feature columns. Marked only: they stay in training."""
    exact_rows: int = Field(0, description="rows that repeat an earlier row")
    groups: int = Field(0, description="distinct rows that occur more than once")
    conflicting_label_groups: int = Field(0, description="duplicate groups whose rows carry different labels")


class TrainTestOverlap(BaseModel):
    test_rows: int
    unseen_share: dict[str, float] = Field(
        default_factory=dict, description="categorical column -> share of test rows with a value not seen in train")
    rows_in_train: float = Field(0, description="share of test rows whose features occur exactly in train")


class Quality(BaseModel):
    near_constant: list[str] = Field(default_factory=list)
    duplicate_columns: list[list[str]] = Field(default_factory=list)
    leakage_suspects: list[str] = Field(default_factory=list)
    missing_patterns: list[list[str]] = Field(
        default_factory=list, description="columns that are always missing in the same rows")
    test_overlap: TrainTestOverlap | None = None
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
    scope: Scope | None = None
    columns: list[ColumnProfile]
    target: TargetProfile
    quality: Quality
    cv_strategy: CVStrategy
    drop: list[str] = Field(default_factory=list, description="names of drop_candidates; Phase 3 decides what to remove")
    drop_candidates: list[DropCandidate] = Field(default_factory=list)
    duplicates: Duplicates = Field(default_factory=Duplicates)
    signal_ranking: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)
