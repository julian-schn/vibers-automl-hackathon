"""Phase 2 agent: script computes the profile; LLM (optional) adds hypotheses from stats only."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

from src.agents.base import AgentContext, try_llm
from src.pipeline.profile import build_profile
from src.schemas.profile import Profile
from src.schemas.task_spec import TaskSpec

SYSTEM = ("You are a data scientist. From the dataset profile statistics, list up to 5 short, "
          "testable feature-engineering hypotheses. Do not invent columns.")


class _Hypotheses(BaseModel):
    hypotheses: list[str]


def run_profiler(df: pd.DataFrame, spec: TaskSpec, ctx: AgentContext) -> Profile:
    profile = build_profile(df, spec.target, spec.id_column, spec.group_column, seed=ctx.seed)
    compact = {
        "target": profile.target.model_dump(),
        "columns": [c.model_dump(exclude={"top_value_ratio"}) for c in profile.columns],
        "quality": profile.quality.model_dump(),
    }

    def ask(llm):
        import json
        return llm.chat_json(SYSTEM, json.dumps(compact), _Hypotheses, ctx.meter)

    if (h := try_llm("profiler", ctx, ask)) is not None:
        profile.hypotheses = profile.hypotheses + h.hypotheses[:5]
    return profile
