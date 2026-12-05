"""Phase 2: the profiler is a script, not an LLM agent (docs/pipeline.md). It reports its choices as
decisions so the reasoning trail shows why rows were sampled, columns marked and the CV split chosen."""

from __future__ import annotations

import pandas as pd

from src.agents.base import AgentContext
from src.pipeline.profile import build_profile
from src.schemas.profile import Profile
from src.schemas.task_spec import TaskSpec


def run_profiler(df: pd.DataFrame, spec: TaskSpec, ctx: AgentContext, test: pd.DataFrame | None = None,
                 max_rows: int | None = None, max_memory_mb: float | None = None) -> Profile:
    profile = build_profile(df, spec.target, spec.id_column, spec.group_column, seed=ctx.seed, test=test,
                            max_rows=max_rows, max_memory_mb=max_memory_mb)
    _explain(profile, ctx)
    return profile


def _explain(p: Profile, ctx: AgentContext) -> None:
    if (sc := p.scope) is not None:
        ctx.decide("profiler", "Scope the data to the budget",
                   f"sample ~{sc.rows_used:,} of {sc.rows_labelled:,} rows" if sc.sampled
                   else f"use all {sc.rows_labelled:,} labelled rows",
                   rationale=[sc.reason, f"{sc.memory_mb:,.0f} MB in memory"],
                   alternatives=[("random sample", "could lose rare classes entirely")] if sc.sampled else [],
                   inputs={"max_rows": sc.max_rows, "max_memory_mb": sc.max_memory_mb})
    if p.quality.missing_target:
        ctx.decide("profiler", "Handle rows without a label", f"exclude {p.quality.missing_target:,} rows",
                   rationale=[f"{p.quality.missing_target:,} rows have no value in '{p.target.name}'",
                              "they cannot be used for training or scoring; they are kept in the dataset file"],
                   alternatives=[("impute the label", "would invent ground truth")])
    labels = {"constant": "constant", "near_constant": "near-constant", "identical": "duplicate column", "id": "identifier"}
    reasons = [f"{d.column}: {labels[d.reason]}, {d.detail}" for d in p.drop_candidates]
    ctx.decide("profiler", "Mark uninformative columns",
               f"mark {len(p.drop_candidates)} of {len(p.columns)} columns" if p.drop_candidates else "nothing to mark",
               rationale=(reasons or ["no constant, duplicate or id-like columns found"])
               + ["marked only: data preparation decides what to remove"],
               inputs={"n_rows": p.n_rows, "n_cols": p.n_cols})

    d = p.duplicates
    if d.exact_rows:
        ctx.decide("profiler", "Handle duplicate rows", f"keep all {d.exact_rows:,} repeated rows",
                   rationale=[f"{d.groups:,} feature combinations occur more than once; "
                              f"{d.conflicting_label_groups:,} of them with different labels",
                              "duplicates stay so training weighs rows like the test set does (Beschluss #13)"],
                   alternatives=[("merge duplicates", "would change class weights relative to the test set")])

    if (ov := p.quality.test_overlap) is not None:
        new = sorted(ov.unseen_share.items(), key=lambda kv: -kv[1])[:5]
        ctx.decide("profiler", "Compare test set with training data",
                   f"{ov.rows_in_train:.1%} of test rows occur exactly in train",
                   rationale=[f"{ov.test_rows:,} test rows"]
                   + ([f"{c}: {v:.1%} of test rows have an unseen value" for c, v in new]
                      or ["every test category also occurs in train"]))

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
