"""Run lifecycle: phases, gates, and the events streamed to the frontend over SSE."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Phase(StrEnum):
    bu = "business_understanding"
    du = "data_understanding"
    dp = "data_preparation"
    mod = "modeling"
    eval = "evaluation"
    dep = "deployment"


class RunStatus(StrEnum):
    queued = "queued"
    running = "running"
    awaiting_approval = "awaiting_approval"
    completed = "completed"
    failed = "failed"


class GateStatus(StrEnum):
    pending = "pending"
    awaiting_approval = "awaiting_approval"
    passed = "passed"
    failed = "failed"


class Gate(BaseModel):
    id: Literal["G1", "G2", "G3", "G4", "G5"]
    label: str
    human: bool = Field(description="True if a user must approve (G1, G2)")
    status: GateStatus = GateStatus.pending
    reason: str | None = None


class GateDecision(BaseModel):
    approved: bool = True
    comment: str | None = None


class RunCreate(BaseModel):
    dataset_id: str
    prompt: str = Field(description="Natural-language description of the use case")
    test_dataset_id: str | None = None
    budget_preset: Literal["quick", "full"] = "quick"
    auto_approve: bool = Field(False, description="Skip human gates (for CLI / CI)")


class Run(BaseModel):
    id: str
    dataset_id: str
    test_dataset_id: str | None = None
    prompt: str
    budget_preset: str
    auto_approve: bool = False
    status: RunStatus = RunStatus.queued
    phase: Phase = Phase.bu
    gates: list[Gate]
    model_id: str | None = None
    best_metrics: dict[str, float] | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime
    updated_at: datetime


EventType = Literal[
    "phase_started", "step", "gate_pending", "gate_passed", "gate_failed",
    "experiment_logged", "run_completed", "error",
]


class Event(BaseModel):
    id: int
    run_id: str
    type: EventType
    phase: Phase | None = None
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    ts: datetime
