"""Inference agent: classification + confidence -> one plain-language sentence."""

from __future__ import annotations

from typing import Any

from src.agents.base import AgentContext, try_llm

SYSTEM = ("Explain an ML routing decision to a business user in one or two sentences. "
          "Mention the predicted class, confidence, and the listed influential inputs. No speculation.")


def template(label: str, confidence: float, runner_up: tuple[str, float] | None,
             drivers: list[tuple[str, Any]]) -> str:
    s = f"Predicted {label} with {confidence:.0%} confidence"
    if runner_up:
        s += f" (next most likely: {runner_up[0]} at {runner_up[1]:.0%})"
    if drivers:
        s += ". Most influential inputs for this model: " + ", ".join(f"{k}={v}" for k, v in drivers)
    return s + "."


def explain(label: str, confidence: float, runner_up: tuple[str, float] | None,
            drivers: list[tuple[str, Any]], ctx: AgentContext, use_llm: bool = True) -> str:
    base = template(label, confidence, runner_up, drivers)
    if not use_llm:
        return base
    out = try_llm("translator", ctx, lambda llm: llm.chat(SYSTEM, base, ctx.meter))
    return out.strip() if out else base
