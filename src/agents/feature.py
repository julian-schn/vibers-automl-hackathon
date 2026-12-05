"""Phase 3 agent: profile -> feature options for TabularFeatures (deterministic for now)."""

from __future__ import annotations

from typing import Any

from src.agents.base import AgentContext
from src.schemas.profile import Profile


def plan_features(profile: Profile, ctx: AgentContext) -> dict[str, Any]:
    dates = [c.name for c in profile.columns if c.type == "date" and c.role != "drop"]
    plan = {"drop": profile.drop, "date_columns": dates, "date_intervals": len(dates) > 1, "missing_flags": True}
    ctx.emit("feature plan ready", {"n_dates": len(dates), "n_dropped": len(profile.drop)})
    n_pairs = len(dates) * (len(dates) - 1) // 2
    missing = [c.name for c in profile.columns if c.missing_ratio > 0 and c.role != "drop"]
    ctx.decide("feature", "Plan feature transforms",
               f"{n_pairs} date intervals, {len(missing)} missing-value flags, {len(profile.drop)} columns dropped",
               rationale=[
                   f"{len(dates)} date columns → every pairwise difference in days (lead times, agreement windows)",
                   "far-future dates (year ≥ 2090, e.g. 2099-12-31) become a flag instead of a number",
                   f"missingness may carry signal → indicator for each column with gaps ({', '.join(missing[:6])}"
                   f"{'…' if len(missing) > 6 else ''})" if missing else "no missing values → no indicators",
                   "categoricals stay native for LightGBM; categories are learned inside each CV fold",
               ],
               alternatives=[("one-hot / target encoding", "not needed for tree models; would add leakage risk")])
    return plan
