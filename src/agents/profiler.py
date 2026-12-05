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
    _explain(profile, ctx)
    return profile


def _explain(p: Profile, ctx: AgentContext) -> None:
    if p.quality.missing_target:
        ctx.decide("profiler", "Handle rows without a label", f"exclude {p.quality.missing_target:,} rows",
                   rationale=[f"{p.quality.missing_target:,} rows have no value in '{p.target.name}'",
                              "they cannot be used for training or scoring; they are kept in the dataset file"],
                   alternatives=[("impute the label", "would invent ground truth")])
    by_name = {c.name: c for c in p.columns}
    reasons = []
    for c in p.drop:
        col = by_name.get(c)
        if c in p.quality.near_constant and col:
            reasons.append(f"{c}: near-constant, top value covers {col.top_value_ratio:.2%} of rows")
        elif any(c in g[1:] for g in p.quality.duplicate_columns):
            twin = next(g[0] for g in p.quality.duplicate_columns if c in g[1:])
            reasons.append(f"{c}: identical to '{twin}'")
        elif col and col.type == "id":
            reasons.append(f"{c}: every value unique, behaves like an identifier")
    ctx.decide("profiler", "Drop uninformative columns",
               f"drop {len(p.drop)} of {len(p.columns)} columns" if p.drop else "keep all columns",
               rationale=reasons or ["no near-constant, duplicate or id-like columns found"],
               inputs={"n_rows": p.n_rows, "n_cols": p.n_cols})

    cv = p.cv_strategy
    if cv.kind == "stratified_group":
        alts = [("stratified (no groups)", f"the task spec names '{cv.group_column}' as the grouping key")]
    elif cv.robustness_group_column:
        alts = [(f"stratified_group on {cv.robustness_group_column} as main split",
                 "grouped folds hide classes that sit in a single group and are pessimistic when test groups "
                 "also appear in train; kept as a robustness check instead")]
    else:
        alts = [("stratified_group", "no column looks like a grouping key")]
    ctx.decide("profiler", "Choose cross-validation strategy",
               f"{cv.kind}{f' on {cv.group_column}' if cv.group_column else ''}, {cv.n_splits} folds",
               rationale=[cv.reason], alternatives=alts)

    t = p.target
    ctx.decide("profiler", "Recommend the metric",
               t.metric_reco,
               rationale=[f"{t.n_classes} classes, largest/smallest class = {t.imbalance_ratio:,.0f}×",
                          "macro averaging weights every class equally, so rare classes count"
                          if t.metric_reco == "macro_f1" else "classes are roughly balanced"],
               alternatives=[("accuracy", f"the majority class alone reaches {max(t.distribution.values()):.1%}")]
               if t.metric_reco == "macro_f1" else [])

    leak = p.quality.leakage_suspects
    ctx.decide("profiler", "Check for target leakage",
               f"{len(leak)} suspect column(s)" if leak else "no leakage suspects",
               rationale=[f"flags columns whose mutual information with the target exceeds 90% of the maximum"]
               + ([f"suspect: {c}" for c in leak]) + [f"top signal: {', '.join(p.signal_ranking[:5])}"])
