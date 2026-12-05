"""Phase 3 agent: profile -> feature options for TabularFeatures (deterministic for now).

Cleaning per docs/pipeline.md step 2: only real IDs and constant columns are removed. Near-constant
and identical columns stay (cheap for trees, and a near-constant flag can mark a rare class).
"""

from __future__ import annotations

from typing import Any

from src.agents.base import AgentContext
from src.schemas.profile import Profile

REMOVE = {"id", "constant"}


def plan_features(profile: Profile, ctx: AgentContext) -> dict[str, Any]:
    drop = sorted(d.column for d in profile.drop_candidates if d.reason in REMOVE)
    kept = [d for d in profile.drop_candidates if d.reason not in REMOVE]
    dates = [c.name for c in profile.columns if c.type == "date" and c.name not in drop]
    cats = [c.name for c in profile.columns if c.type == "categorical" and c.name not in drop and c.cardinality >= 3]
    plan = {"drop": drop, "date_columns": dates, "date_intervals": len(dates) > 1, "missing_flags": True,
            "equality_flags": True, "frequency_encoding": True}
    ctx.emit("feature plan ready", {"n_dates": len(dates), "n_dropped": len(drop)})
    n_pairs = len(dates) * (len(dates) - 1) // 2
    missing = [c.name for c in profile.columns if c.missing_ratio > 0 and c.name not in drop]
    ctx.decide("feature", "Plan feature transforms",
               f"{n_pairs} date intervals, {len(missing)} missing-value flags, {len(drop)} columns dropped",
               rationale=[
                   f"drop only IDs and constant columns: {', '.join(drop) or 'none'}",
                   f"kept although marked by the profiler: {', '.join(f'{d.column} ({d.reason})' for d in kept)}"
                   if kept else "no other marked columns",
                   f"{len(dates)} date columns → every pairwise difference in days (lead times, agreement windows)",
                   "far-future dates (year ≥ 2090, e.g. 2099-12-31) become a flag instead of a number",
                   f"missingness may carry signal → indicator for each column with gaps ({', '.join(missing[:6])}"
                   f"{'…' if len(missing) > 6 else ''})" if missing else "no missing values → no indicators",
                   "equality flags for column pairs with a shared vocabulary, chosen inside each fold",
                   f"frequency encoding for {len(cats)} categorical column(s) with ≥ 3 levels, learned inside each fold",
                   "categoricals stay native for LightGBM; categories are learned inside each CV fold",
               ],
               alternatives=[("one-hot / target encoding", "not needed for tree models; the linear variant adds them")])
    return plan
