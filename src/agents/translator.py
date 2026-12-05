"""Inference agent: classification + confidence -> one plain-language sentence."""

from __future__ import annotations

from typing import Any, Literal

from src.agents.base import AgentContext, try_llm

Lang = Literal["en", "de"]

SYSTEM = ("Explain an ML routing decision to a business user in one or two sentences. "
          "Mention the predicted class, confidence, and the listed influential inputs. No speculation.")


def _pct_de(v: float) -> str:
    return f"{v:.0%}".replace("%", " %")


def template(label: str, confidence: float, runner_up: tuple[str, float] | None,
             drivers: list[tuple[str, Any]], lang: Lang = "en") -> str:
    if lang == "de":
        s = f"Vorhersage {label} mit {_pct_de(confidence)} Sicherheit"
        if runner_up:
            s += f" (zweitwahrscheinlichste Klasse: {runner_up[0]} mit {_pct_de(runner_up[1])})"
        if drivers:
            s += ". Einflussreichste Eingaben für dieses Modell: " + ", ".join(f"{k}={v}" for k, v in drivers)
        return s + "."
    s = f"Predicted {label} with {confidence:.0%} confidence"
    if runner_up:
        s += f" (next most likely: {runner_up[0]} at {runner_up[1]:.0%})"
    if drivers:
        s += ". Most influential inputs for this model: " + ", ".join(f"{k}={v}" for k, v in drivers)
    return s + "."


def explain(label: str, confidence: float, runner_up: tuple[str, float] | None,
            drivers: list[tuple[str, Any]], ctx: AgentContext, use_llm: bool = True, lang: Lang = "en") -> str:
    base = template(label, confidence, runner_up, drivers, lang)
    if not use_llm:
        return base
    system = SYSTEM + " Answer in German." if lang == "de" else SYSTEM
    out = try_llm("translator", ctx, lambda llm: llm.chat(system, base, ctx.meter))
    return out.strip() if out else base
