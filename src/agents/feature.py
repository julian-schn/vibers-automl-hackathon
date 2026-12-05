"""Phase 3 agent: profile -> feature options for TabularFeatures (deterministic for now)."""

from __future__ import annotations

from typing import Any

from src.agents.base import AgentContext
from src.schemas.profile import Profile


def plan_features(profile: Profile, ctx: AgentContext) -> dict[str, Any]:
    dates = [c.name for c in profile.columns if c.type == "date" and c.role != "drop"]
    plan = {"drop": profile.drop, "date_columns": dates, "date_intervals": len(dates) > 1, "missing_flags": True}
    ctx.emit("feature plan ready", {"n_dates": len(dates), "n_dropped": len(profile.drop)})
    return plan
