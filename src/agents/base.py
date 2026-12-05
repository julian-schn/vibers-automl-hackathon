"""Shared agent plumbing: every agent = deterministic tool + optional LLM step.

Agents report *what they decided and why* through ``ctx.decide(...)``; the orchestrator
turns that into "decision" events, so the frontend can show the agent's reasoning.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.llm.client import TokenMeter
from src.llm.registry import get_llm
from src.schemas.run import AgentDecision

log = logging.getLogger(__name__)

Emit = Callable[[str, dict], None]  # (message, data) -> None


@dataclass
class AgentContext:
    meter: TokenMeter = field(default_factory=TokenMeter)
    emit: Emit = lambda msg, data: None
    on_decision: Callable[[AgentDecision], None] = lambda d: None
    seed: int = 42
    llm_log: dict[str, list[dict]] = field(default_factory=dict)
    # hard budget (task_spec.budget); None = unlimited
    max_tokens: int | None = None
    max_seconds: float | None = None
    elapsed: Callable[[], float] = lambda: 0.0

    def tokens_left(self) -> int | None:
        return None if self.max_tokens is None else self.max_tokens - self.meter.total

    def over_time(self) -> bool:
        return self.max_seconds is not None and self.elapsed() >= self.max_seconds

    def time_note(self) -> str:
        return f"{self.elapsed():.0f}s of {self.max_seconds:.0f}s compute budget used"

    def decide(self, agent: str, title: str, decision: str, rationale: list[str] | None = None,
               inputs: dict[str, Any] | None = None, alternatives: list[tuple[str, str]] | None = None,
               source: str = "rules") -> AgentDecision:
        exchanges = self.llm_log.pop(agent, [])
        d = AgentDecision(
            agent=agent, title=title, decision=decision, rationale=rationale or [], inputs=inputs or {},
            alternatives=[{"option": o, "why_not": w} for o, w in (alternatives or [])],
            source="llm" if exchanges else source, llm=exchanges,
        )
        self.on_decision(d)
        return d


def try_llm(agent: str, ctx: AgentContext, fn):
    """Run ``fn(llm)`` if the agent has a live LLM; return None on missing config or error.

    The prompt/response exchanges are kept in ``ctx.llm_log[agent]`` and attached to the
    agent's next ``ctx.decide(...)``.
    """
    llm = get_llm(agent)
    if llm is None:
        ctx.emit(f"{agent}: deterministic fallback (no LLM configured)", {"agent": agent, "llm": "fallback"})
        return None
    reserve = getattr(llm, "max_tokens", 0) or 0  # a call may use up to this many completion tokens
    left = ctx.tokens_left()
    if left is not None and left <= reserve:
        ctx.emit(f"{agent}: token budget exhausted, using fallback", {"agent": agent, "llm": "budget"})
        ctx.decide("orchestrator", f"Token budget: {agent} skips its LLM call", "use rule-based fallback",
                   rationale=[f"{ctx.meter.total:,} of {ctx.max_tokens:,} tokens used, {max(left, 0):,} left",
                              f"one call may use up to {reserve:,} completion tokens plus the prompt",
                              "hard budget: never start a call that could exceed it"],
                   source="rules")
        return None
    try:
        out = fn(llm)
        ctx.emit(f"{agent}: used {llm.model}", {"agent": agent, "llm": llm.model})
        return out
    except Exception as e:  # provider down, bad JSON, ...: never fail the run because of the LLM
        log.warning("%s LLM call failed: %s", agent, e)
        ctx.emit(f"{agent}: LLM failed, using fallback ({type(e).__name__})", {"agent": agent, "llm": "error"})
        return None
    finally:
        if llm.transcript:
            ctx.llm_log.setdefault(agent, []).extend(llm.transcript)
