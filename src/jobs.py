"""In-process background runner. Single node is enough for the hackathon (no Celery/Redis)."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor

from src.orchestrator import Orchestrator

log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="run")
_active: dict[str, Future] = {}


def submit(run_id: str) -> None:
    if (f := _active.get(run_id)) and not f.done():
        log.info("run %s already active", run_id)
        return
    _active[run_id] = _pool.submit(lambda: Orchestrator(run_id).advance())


def is_active(run_id: str) -> bool:
    return bool((f := _active.get(run_id)) and not f.done())
