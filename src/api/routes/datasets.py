from typing import Any

from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel

from src import store
from src.api.deps import not_found

router = APIRouter(prefix="/datasets", tags=["datasets"])


class DatasetMeta(BaseModel):
    dataset_id: str
    filename: str
    n_rows: int
    n_cols: int
    columns: list[str]
    created_at: str


class DatasetPreview(DatasetMeta):
    preview: list[dict[str, Any]]


@router.post("", response_model=DatasetMeta, status_code=201, summary="Upload a CSV dataset")
async def upload(file: UploadFile = File(...)):
    return store.save_dataset(await file.read(), file.filename or "data.csv")


@router.get("", response_model=list[DatasetMeta], summary="All uploaded datasets, newest first")
def list_all():
    return store.list_datasets()


@router.get("/{dataset_id}", response_model=DatasetPreview, summary="Dataset metadata + first 20 rows")
def get(dataset_id: str):
    try:
        meta = store.dataset_meta(dataset_id)
        head = store.load_dataset(dataset_id, nrows=20)
    except FileNotFoundError:
        raise not_found("dataset", dataset_id)
    return {**meta, "preview": head.astype(object).where(head.notna(), None).to_dict(orient="records")}
