"""Shared agent plumbing: every agent = deterministic tool + optional LLM step."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from src.llm.client import TokenMeter
from src.llm.registry import get_llm

log = logging.getLogger(__name__)

Emit = Callable[[str, dict], None]  # (message, data) -> None


@dataclass
class AgentContext:
    meter: TokenMeter = field(default_factory=TokenMeter)
    emit: Emit = lambda msg, data: None
    seed: int = 42


def try_llm(agent: str, ctx: AgentContext, fn):
    """Run ``fn(llm)`` if the agent has a live LLM; return None on missing config or error."""
    llm = get_llm(agent)
    if llm is None:
        ctx.emit(f"{agent}: deterministic fallback (no LLM configured)", {"agent": agent, "llm": "fallback"})
        return None
    try:
        out = fn(llm)
        ctx.emit(f"{agent}: used {llm.model}", {"agent": agent, "llm": llm.model})
        return out
    except Exception as e:  # provider down, bad JSON, ...: never fail the run because of the LLM
        log.warning("%s LLM call failed: %s", agent, e)
        ctx.emit(f"{agent}: LLM failed, using fallback ({type(e).__name__})", {"agent": agent, "llm": "error"})
        return None
