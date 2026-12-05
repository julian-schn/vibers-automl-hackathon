"""Phase 3 agent: generic generators (always) + LLM feature hypotheses (optional, kept only if they help).

Cleaning per docs/pipeline.md step 2: only real IDs and constant columns are removed. Near-constant
and identical columns stay (cheap for trees, and a near-constant flag can mark a rare class).

Step 3b: the LLM sees only ``profile_for_llm`` + the task spec, returns a JSON ``FeatureSpec``; valid
ops are ablated one by one on the fixed folds and kept only if Macro-F1 improves by ``MIN_GAIN``.
Without an LLM nothing extra is added and no ablation runs (no extra cost).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import AgentContext, try_llm
from src.features.spec import MAX_OPS, FeatureSpec, validate_ops
from src.pipeline.llm_view import profile_for_llm
from src.schemas.profile import Profile
from src.schemas.task_spec import TaskSpec

REMOVE = {"id", "constant"}
MIN_GAIN = 0.002          # Macro-F1 a proposal must add to be kept (below this is fold noise)
ABLATION_TREES = 100      # small, fixed model for the ablation: cheap and comparable

SYSTEM = (
    "You are a feature engineer for tabular classification. From the dataset profile, propose at most "
    f"{MAX_OPS} new features that could help predict the target. Only use these ops: "
    "date_diff(a,b) = days from date a to date b; eq_flag(a,b) = 1 if a equals b; ratio(a,b) = a/b for "
    "numeric columns; is_value(a,value) = 1 if column a equals value. Use only column names from the profile. "
    "Pairwise date differences, missing flags, equality flags for columns with shared values and frequency "
    "encodings are already generated automatically: do not repeat them. Give a one-sentence reason each."
)


def plan_features(profile: Profile, ctx: AgentContext, spec: TaskSpec | None = None, X: pd.DataFrame | None = None,
                  y: pd.Series | None = None, folds: np.ndarray | None = None,
                  ablation_out: list[dict] | None = None) -> dict[str, Any]:
    """Return the TabularFeatures options. Ablation results (if an LLM proposed ops) go to ``ablation_out``."""
    drop = sorted(d.column for d in profile.drop_candidates if d.reason in REMOVE)
    kept = [d for d in profile.drop_candidates if d.reason not in REMOVE]
    dates = [c.name for c in profile.columns if c.type == "date" and c.name not in drop]
    cats = [c.name for c in profile.columns if c.type == "categorical" and c.name not in drop and c.cardinality >= 3]
    plan = {"drop": drop, "date_columns": dates, "date_intervals": len(dates) > 1, "missing_flags": True,
            "equality_flags": True, "frequency_encoding": True, "extra": []}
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
    if X is not None and y is not None and folds is not None:
        extra, results = _llm_hypotheses(profile, spec, plan, X, y, folds, ctx)
        plan["extra"] = extra
        if ablation_out is not None:
            ablation_out.extend(results)
    return plan


def _llm_hypotheses(profile: Profile, spec: TaskSpec | None, plan: dict[str, Any], X: pd.DataFrame,
                    y: pd.Series, folds: np.ndarray, ctx: AgentContext) -> tuple[list[dict], list[dict]]:
    view = profile_for_llm(profile)
    task = {"target": profile.target.name, "metric": spec.metric.primary if spec else "macro_f1"}

    def ask(llm):
        return llm.chat_json(SYSTEM, json.dumps({"task": task, "profile": view}), FeatureSpec, ctx.meter)

    proposal = try_llm("feature", ctx, ask)
    if proposal is None:
        return [], []  # fallback: generic generators only, no ablation cost
    types = {c.name: c.type for c in profile.columns if c.name not in plan["drop"]}
    ops, rejected = validate_ops(proposal.features, types)
    results = _ablate(X, y, folds, plan, ops, ctx.seed) if ops else []
    keep = [r for r in results if r["delta"] >= MIN_GAIN]
    ctx.decide("feature", "Test LLM feature hypotheses", f"keep {len(keep)} of {len(proposal.features)} proposed",
               rationale=[f"{r['name']}: Macro-F1 {r['delta']:+.4f} vs without ({r['reason'] or 'no reason given'})"
                          for r in results]
               + [f"rejected {op.op}({op.a}, {op.b or op.value}): {why}" for op, why in rejected]
               + [f"kept only if Macro-F1 improves by ≥ {MIN_GAIN} on the fixed folds "
                  f"({ABLATION_TREES}-tree LightGBM, same seed)"],
               inputs={"proposed": len(proposal.features), "valid": len(ops)}, source="llm")
    return [r["op"] for r in keep], results


def _ablate(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, plan: dict[str, Any], ops: list, seed: int) -> list[dict]:
    """Score the plan without and with each op on the same folds."""
    from src.models.train_cv import train_cv  # local: keeps agents importable without lightgbm side effects

    params = {"n_estimators": ABLATION_TREES}
    feats = dict(plan)
    base = train_cv(X, y, folds, params, feats, seed=seed).metrics["macro_f1"]
    results = []
    for op in ops:
        d = op.model_dump(exclude={"reason"})
        score = train_cv(X, y, folds, params, {**feats, "extra": [d]}, seed=seed).metrics["macro_f1"]
        results.append({"name": op.name, "op": d, "reason": op.reason, "base_macro_f1": round(base, 4),
                        "macro_f1": round(score, 4), "delta": round(score - base, 4)})
    return results
