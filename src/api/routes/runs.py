import asyncio
import csv
import json
from itertools import islice
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from sse_starlette.sse import EventSourceResponse

from src import jobs, store
from src.agents.run_summary import RunSummary, summarize_run
from src.api.deps import not_found
from src.orchestrator import create_run, decide_gate
from src.schemas.decision import Decision
from src.schemas.experiment import CVReport, Experiment
from src.schemas.profile import Profile
from src.schemas.run import Event, GateDecision, GateStatus, Run, RunCreate, RunStatus
from src.schemas.task_spec import TaskSpec

router = APIRouter(prefix="/runs", tags=["runs"])
TERMINAL = {RunStatus.completed, RunStatus.failed}


def _run(run_id: str) -> Run:
    try:
        return store.load_run(run_id)
    except FileNotFoundError:
        raise not_found("run", run_id)


def _artifact(run_id: str, name: str):
    _run(run_id)
    path = store.run_dir(run_id) / name
    if not path.exists():
        raise HTTPException(409, f"'{name}' not produced yet for run '{run_id}'")
    return path


@router.post("", response_model=Run, status_code=201, summary="Start a run (Phase 1 begins immediately)")
def start(req: RunCreate):
    try:
        run = create_run(req)
    except FileNotFoundError as e:
        raise not_found("dataset", str(e))
    jobs.submit(run.id)
    return run


@router.get("", response_model=list[Run])
def list_all():
    return store.list_runs()


@router.get("/{run_id}", response_model=Run)
def get(run_id: str):
    return _run(run_id)


@router.get("/{run_id}/events", summary="Server-Sent Events stream of run progress",
            description="Each SSE message: `event` = Event.type, `id` = Event.id, `data` = Event JSON. "
                        "Reconnect with the `Last-Event-ID` header (or `?after=`) to replay missed events. "
                        "The stream closes after `run_completed` or `error`, or when the run pauses at a gate.")
async def events(run_id: str, request: Request, after: int = 0):
    _run(run_id)
    last = int(request.headers.get("last-event-id", after) or 0)

    async def gen():
        nonlocal last
        while True:
            for ev in store.read_events(run_id, after=last):
                last = ev.id
                yield {"event": ev.type, "id": str(ev.id), "data": ev.model_dump_json()}
            run = store.load_run(run_id)
            idle = run.status in TERMINAL or (run.status == RunStatus.awaiting_approval and not jobs.is_active(run_id))
            if idle and not store.read_events(run_id, after=last):
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.5)

    return EventSourceResponse(gen(), ping=15)


@router.get("/{run_id}/events/log", response_model=list[Event], summary="All events as JSON (non-streaming)")
def events_log(run_id: str, after: int = 0):
    _run(run_id)
    return store.read_events(run_id, after)


@router.get("/{run_id}/task-spec", response_model=TaskSpec)
def get_task_spec(run_id: str):
    return TaskSpec.model_validate(store.read_yaml(_artifact(run_id, "task_spec.yaml")))


@router.put("/{run_id}/task-spec", response_model=TaskSpec, summary="Edit task_spec while G1 awaits approval")
def put_task_spec(run_id: str, spec: TaskSpec):
    run = _run(run_id)
    g1 = next(g for g in run.gates if g.id == "G1")
    if g1.status != GateStatus.awaiting_approval:
        raise HTTPException(409, "task_spec can only be edited while G1 awaits approval")
    spec.source = "user"
    d = store.run_dir(run_id)
    store.write_yaml(d / "task_spec.yaml", spec.model_dump(mode="json"))
    (d / "task_spec.user_edited").touch()
    return spec


@router.post("/{run_id}/gates/{gate_id}/approve", response_model=Run,
             summary="Approve or reject a human gate (G1, G2); the run resumes in the background")
def approve(run_id: str, gate_id: Literal["G1", "G2"], decision: GateDecision):
    _run(run_id)
    try:
        run = decide_gate(run_id, gate_id, decision.approved, decision.comment)
    except ValueError as e:
        raise HTTPException(409, str(e))
    jobs.submit(run_id)
    return run


@router.get("/{run_id}/profile", response_model=Profile)
def profile(run_id: str):
    return store.read_json(_artifact(run_id, "profile.json"))


@router.get("/{run_id}/profile/llm", response_model=dict[str, Any],
            summary="Compact profile view (<= ~4k tokens) that LLM prompts receive instead of profile.json")
def profile_llm(run_id: str):
    return store.read_json(_artifact(run_id, "profile_llm.json"))


@router.get("/{run_id}/schema", response_class=PlainTextResponse,
            summary="Generated pandera schema.py that checks new data (feature columns, target excluded)")
def schema(run_id: str):
    return _artifact(run_id, "schema.py").read_text()


@router.get("/{run_id}/experiments", response_model=list[Experiment])
def experiments(run_id: str):
    path = store.run_dir(run_id) / "experiments.jsonl"
    _run(run_id)
    return [json.loads(line) for line in open(path)] if path.exists() else []


@router.get("/{run_id}/evaluation", response_model=CVReport, summary="CV metrics, per-class F1, confusion matrix")
def evaluation(run_id: str):
    return store.read_json(_artifact(run_id, "cv_report.json"))


@router.get("/{run_id}/decision", response_model=Decision,
            summary="Validator Go / No-Go: reason, rollback phase, success criteria, leakage findings")
def decision(run_id: str):
    return store.read_json(_artifact(run_id, "decision.json"))


@router.get("/{run_id}/feature-plan", response_model=dict[str, Any])
def feature_plan(run_id: str):
    return store.read_json(_artifact(run_id, "feature_plan.json"))


@router.get("/{run_id}/submission", response_class=FileResponse, summary="Download predictions CSV")
def submission(run_id: str):
    return FileResponse(_artifact(run_id, "submission.csv"), media_type="text/csv",
                        filename=f"{run_id}_submission.csv")


@router.post("/{run_id}/summary", response_model=RunSummary, summary="Explain the completed run in plain English (or German with ?lang=de)")
def summary(run_id: str, lang: Literal["en", "de"] = "en"):
    run = _run(run_id)
    if run.status != RunStatus.completed:
        raise HTTPException(409, "Run is still in progress" if run.status != RunStatus.failed else "Run failed")
    return summarize_run(run, lang)


@router.get("/{run_id}/submission/preview", summary="Preview up to five saved predictions")
def submission_preview(run_id: str):
    with _artifact(run_id, "submission.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {"columns": reader.fieldnames or [], "rows": list(islice(reader, 5))}


@router.get("/{run_id}/model-card", response_class=FileResponse,
            summary="Download the model card (Markdown): scores incl. FPR, cost, limits")
def model_card(run_id: str):
    return FileResponse(_artifact(run_id, "model_card.md"), media_type="text/markdown; charset=utf-8",
                        filename=f"{run_id}_model_card.md")


@router.get("/{run_id}/project", response_class=FileResponse,
            summary="Download the runnable inference project (zip): predict CLI, model, schema, tests")
def project(run_id: str):
    return FileResponse(_artifact(run_id, "project.zip"), media_type="application/zip",
                        filename=f"{run_id}_project.zip")
