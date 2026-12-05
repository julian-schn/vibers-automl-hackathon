import io
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.deps import not_found
from src.predict import load_model, predict_frame, predict_rows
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


@router.get("", response_model=list[ModelMeta])
def list_all():
    return store.list_models()


@router.get("/{model_id}", response_model=ModelMeta)
def get(model_id: str):
    _check(model_id)
    return load_model(model_id)[1]


@router.post("/{model_id}/predict", response_model=PredictResponse,
             summary="Classify rows: label + confidence + top-k + plain-language explanation")
def predict(model_id: str, req: PredictRequest):
    _check(model_id)
    try:
        return predict_rows(model_id, req.rows, req.top_k, req.explain)
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"could not score rows: {e}")


@router.post("/{model_id}/predict/batch", response_class=StreamingResponse,
             summary="Upload a CSV, download id,prediction CSV")
async def predict_batch(model_id: str, file: UploadFile = File(...)):
    _check(model_id)
    df = pd.read_csv(io.BytesIO(await file.read()), low_memory=False)
    out = predict_frame(model_id, df).to_csv(index=False)
    return StreamingResponse(iter([out]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{model_id}_predictions.csv"'})
