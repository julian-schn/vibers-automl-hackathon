"""File-based storage under outputs/ (gitignored). One folder per dataset, run and model."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import get_settings
from src.schemas.run import Event, Run

_locks: dict[str, threading.Lock] = {}
_global = threading.Lock()


def _lock(key: str) -> threading.Lock:
    with _global:
        return _locks.setdefault(key, threading.Lock())


def now() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def root() -> Path:
    return get_settings().outputs_dir


# ---------- datasets ----------
def dataset_dir(dataset_id: str) -> Path:
    return root() / "datasets" / dataset_id


def save_dataset(raw: bytes, filename: str) -> dict[str, Any]:
    ds_id = new_id("ds")
    d = dataset_dir(ds_id)
    d.mkdir(parents=True)
    (d / "data.csv").write_bytes(raw)
    df = pd.read_csv(d / "data.csv", low_memory=False)
    meta = {"dataset_id": ds_id, "filename": filename, "n_rows": len(df), "n_cols": df.shape[1],
            "columns": list(df.columns), "created_at": now().isoformat()}
    write_json(d / "meta.json", meta)
    return meta


def load_dataset(dataset_id: str, nrows: int | None = None) -> pd.DataFrame:
    path = dataset_dir(dataset_id) / "data.csv"
    if not path.exists():
        raise FileNotFoundError(dataset_id)
    return pd.read_csv(path, low_memory=False, nrows=nrows)


def list_datasets() -> list[dict[str, Any]]:
    d = root() / "datasets"
    metas = [read_json(p) for p in d.glob("*/meta.json")] if d.exists() else []
    return sorted(metas, key=lambda m: m["created_at"], reverse=True)


def dataset_meta(dataset_id: str) -> dict[str, Any]:
    return read_json(dataset_dir(dataset_id) / "meta.json")


# ---------- runs ----------
RUN_STATE = "run_state.json"
LEGACY_RUN_STATE = "run.json"  # runs written before issue #8


def run_dir(run_id: str) -> Path:
    return root() / "runs" / run_id


def _run_state_path(d: Path) -> Path | None:
    for name in (RUN_STATE, LEGACY_RUN_STATE):
        if (d / name).exists():
            return d / name
    return None


def save_run(run: Run) -> None:
    run.updated_at = now()
    run_dir(run.id).mkdir(parents=True, exist_ok=True)
    with _lock(run.id + ":run"):
        (run_dir(run.id) / RUN_STATE).write_text(run.model_dump_json(indent=2))


def load_run(run_id: str) -> Run:
    path = _run_state_path(run_dir(run_id))
    if path is None:
        raise FileNotFoundError(run_id)
    return Run.model_validate_json(path.read_text())


def list_runs() -> list[Run]:
    d = root() / "runs"
    paths = [_run_state_path(p) for p in d.iterdir() if p.is_dir()] if d.exists() else []
    runs = [Run.model_validate_json(p.read_text()) for p in paths if p is not None]
    return sorted(runs, key=lambda r: r.created_at, reverse=True)


def append_event(run_id: str, **fields: Any) -> Event:
    path = run_dir(run_id) / "events.jsonl"
    with _lock(run_id + ":events"):
        n = sum(1 for _ in open(path)) if path.exists() else 0
        ev = Event(id=n + 1, run_id=run_id, ts=now(), **fields)
        with open(path, "a") as f:
            f.write(ev.model_dump_json() + "\n")
    return ev


def read_events(run_id: str, after: int = 0) -> list[Event]:
    path = run_dir(run_id) / "events.jsonl"
    if not path.exists():
        return []
    return [e for e in (Event.model_validate_json(line) for line in open(path)) if e.id > after]


# ---------- models ----------
def model_dir(model_id: str) -> Path:
    return root() / "models" / model_id


def list_models() -> list[dict[str, Any]]:
    d = root() / "models"
    metas = [read_json(p) for p in d.glob("*/meta.json")] if d.exists() else []
    return sorted(metas, key=lambda m: m["created_at"], reverse=True)


# ---------- helpers ----------
def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path.name)
    return json.loads(path.read_text())


def write_yaml(path: Path, obj: Any) -> None:
    path.write_text(yaml.safe_dump(obj, sort_keys=False))


def read_yaml(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path.name)
    return yaml.safe_load(path.read_text())
