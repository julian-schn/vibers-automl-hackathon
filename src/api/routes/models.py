import io
import json
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.deps import not_found
from src.predict import InputError, check_model_input, load_model, predict_frame, predict_rows
from src.schemas.prediction import PredictRequest, PredictResponse
from src import store

router = APIRouter(prefix="/models", tags=["models"])


class ModelMeta(BaseModel):
    model_id: str
    run_id: str
    target: str
    id_column: str | None
    classes: list[str]
    metrics: dict[str, float]
    params: dict[str, Any]
    drivers: list[str]
    input_columns: list[str]
    created_at: str
    fit_seconds: float


def _check(model_id: str) -> None:
    try:
        load_model(model_id)
    except FileNotFoundError:
        raise not_found("model", model_id)


class InputProblems(BaseModel):
    message: str
    errors: list[str]
    warnings: list[str]


class InputCheckError(BaseModel):
    detail: InputProblems


WARNINGS_HEADER = "X-Input-Warnings"  # JSON list of input-check warnings (unseen categories, extra columns)
_INPUT_RESPONSES = {422: {"model": InputCheckError,
                          "description": "Input does not match the model's schema.py (`detail.errors`)"}}


def _input_check(model_id: str, df: pd.DataFrame) -> dict[str, str]:
    """Run the Phase 6 input check: 422 on errors, else the warnings as a response header."""
    try:
        warnings = check_model_input(model_id, df).warnings
    except InputError as e:
        raise HTTPException(422, {"message": "input does not match the model schema",
                                  "errors": e.check.errors, "warnings": e.check.warnings})
    return {WARNINGS_HEADER: json.dumps(warnings)} if warnings else {}


@router.get("", response_model=list[ModelMeta])
def list_all():
    return store.list_models()


@router.get("/{model_id}", response_model=ModelMeta)
def get(model_id: str):
    _check(model_id)
    return load_model(model_id)[1]


@router.post("/{model_id}/predict", response_model=PredictResponse,
             summary="Classify rows: label + confidence + top-k + plain-language explanation",
             responses=_INPUT_RESPONSES)
def predict(model_id: str, req: PredictRequest, response: Response):
    _check(model_id)
    response.headers.update(_input_check(model_id, pd.DataFrame(req.rows)))
    try:
        return predict_rows(model_id, req.rows, req.top_k, req.explain, check=False, lang=req.lang)
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"could not score rows: {e}")


@router.post("/{model_id}/predict/batch", response_class=StreamingResponse,
             summary="Upload a CSV, download id,prediction CSV", responses=_INPUT_RESPONSES)
async def predict_batch(model_id: str, file: UploadFile = File(...), lang: Literal["en", "de"] = "en"):
    # lang is accepted for symmetry with /predict; the CSV holds ids and labels only, no generated text
    _check(model_id)
    df = pd.read_csv(io.BytesIO(await file.read()), low_memory=False)
    headers = _input_check(model_id, df)
    out = predict_frame(model_id, df, check=False).to_csv(index=False)
    return StreamingResponse(iter([out]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{model_id}_predictions.csv"',
                                      **headers})
