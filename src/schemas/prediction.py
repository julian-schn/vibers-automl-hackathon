"""Inference contract: rows in, label + confidence + plain-language explanation out."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    top_k: int = Field(3, ge=1, le=20)
    explain: bool = True
    lang: Literal["en", "de"] = "en"  # language of the plain-language explanation


class ClassScore(BaseModel):
    label: str
    probability: float


class Prediction(BaseModel):
    row_id: str | None = None
    label: str
    confidence: float
    top_k: list[ClassScore]
    explanation: str | None = None


class PredictResponse(BaseModel):
    model_id: str
    predictions: list[Prediction]
