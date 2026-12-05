"""Model catalog (configs/model_catalog.yaml) and the Phase 1 prefilter by hard constraints.

Only constraints the user stated remove a model; everything else is left to the Phase 4
screening, because rules about the data can be wrong and a short CV run cannot.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from src.config import ROOT
from src.schemas.task_spec import Constraints, ModelChoice

CATALOG_PATH = ROOT / "configs" / "model_catalog.yaml"
DEFAULT_MODEL = "lightgbm"


class CatalogEntry(BaseModel):
    name: str
    cls: str = Field(alias="class")
    aliases: list[str] = Field(default_factory=list)
    role: str = ""
    explainable: bool
    cpu: bool
    categorical: bool
    class_weight: bool
    proba: bool
    speed: Literal["fast", "medium", "slow"]


def load_catalog(path: Path | None = None) -> list[CatalogEntry]:
    data = yaml.safe_load((path or CATALOG_PATH).read_text()) or {}
    return [CatalogEntry.model_validate(m) for m in data.get("models", [])]


_ONLY = r"(?:only|just|exclusively|nur|ausschlie(?:ß|ss)lich)"


def requested_models(prompt: str, catalog: list[CatalogEntry]) -> list[str]:
    """Models the user explicitly restricts the search to ("only LightGBM", "nur CatBoost")."""
    out = []
    for e in catalog:
        names = [e.name, *e.aliases]
        if any(re.search(rf"\b{_ONLY}\b[^.\n]{{0,40}}\b{re.escape(n)}\b", prompt, re.I) for n in names):
            out.append(e.name)
    return out


def constraints_from_prompt(prompt: str, catalog: list[CatalogEntry]) -> Constraints:
    """Rule-based reading of hard constraints in the use-case text (English and German)."""
    p = prompt.lower()
    return Constraints(
        cpu_only=True,  # hackathon scope: CPU only (task_spec.budget.hardware)
        explainable_required=bool(re.search(r"explainab|interpretab|erkl(?:ä|ae)rbar|nachvollziehbar|transparent", p)),
        proba_required=bool(re.search(r"probabilit|wahrscheinlichkeit|confidence|konfidenz", p)),
        fast_inference=bool(re.search(r"low latency|real[- ]?time|latenz|echtzeit|fast inference|small model|kleines modell", p)),
        requested_models=requested_models(prompt, catalog),
    )


def prefilter(catalog: list[CatalogEntry], c: Constraints) -> tuple[list[ModelChoice], list[ModelChoice]]:
    """Split the catalog into candidates and excluded models, each with a reason."""
    names = {e.name for e in catalog}
    requested = [m for m in c.requested_models if m in names]
    keep: list[ModelChoice] = []
    drop: list[ModelChoice] = []
    for e in catalog:
        if requested and e.name not in requested:
            drop.append(ModelChoice(name=e.name, reason=f"user asked only for {', '.join(requested)}"))
            continue
        if e.name == DEFAULT_MODEL and not requested:
            note = "; explain via feature importance" if c.explainable_required else ""
            keep.append(ModelChoice(name=e.name, reason=f"{e.role} (never removed unless other models are requested){note}"))
            continue
        why_not = ("needs a GPU, only CPU allowed" if c.cpu_only and not e.cpu
                   else "not intrinsically explainable, explainability required" if c.explainable_required and not e.explainable
                   else "no class probabilities, probabilities required" if c.proba_required and not e.proba
                   else "too slow for the latency requirement" if c.fast_inference and e.speed == "slow"
                   else None)
        if why_not and not (requested and e.name in requested):
            drop.append(ModelChoice(name=e.name, reason=why_not))
        else:
            keep.append(ModelChoice(name=e.name, reason=e.role or "in the portfolio"))
    if not keep:  # never leave Phase 4 without a model
        keep.append(ModelChoice(name=DEFAULT_MODEL, reason="fallback: no model met every constraint"))
        drop = [d for d in drop if d.name != DEFAULT_MODEL]
    return keep, drop
