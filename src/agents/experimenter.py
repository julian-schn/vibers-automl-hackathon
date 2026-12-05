"""Phase 4 agent (steps 1-4): baselines, then screen the prefiltered portfolio on fixed folds.

1. Baselines: Dummy (most frequent class) + the brief's DecisionTree, same folds.
2. Screening: every model in ``task_spec.candidate_models`` with default params, cheap ->
   expensive (catalog ``speed``), each on its pipeline variant (``src/models/portfolio.py``).
3. The top 2 by CV Macro-F1 go on to tuning (#16); until then the best one is deployed.

Every run (baselines included) is one line in experiments.jsonl. An LLM step can later
propose the next config by reading that file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import AgentContext
from src.agents.validator import BASELINES, baseline_run
from src.models.catalog import load_catalog
from src.models.portfolio import TOP_K, plan_candidates, top_k
from src.models.train_cv import CVResult, train_cv
from src.schemas.experiment import Experiment

# CatBoost (16 classes) costs ~30 s per fold for 100 iterations on 13k rows; on the full data one
# screening run would take ~10 min. A slow model only starts while this share of the budget is left.
SLOW_MIN_BUDGET_SHARE = 0.5
BASELINE_LABEL = {"dummy": "Dummy (most frequent class)", "decision_tree": "DecisionTree (brief)"}


@dataclass
class Screening:
    best: CVResult
    top: list[CVResult]
    baselines: dict[str, dict]           # kind -> {metrics, fold_macro_f1, seconds}
    log: list[Experiment] = field(default_factory=list)


def _short(params: dict[str, Any]) -> str:
    keys = ("n_estimators", "iterations", "class_weight", "auto_class_weights", "min_child_samples",
            "max_delta_step", "max_iter", "min_samples_leaf")
    return ", ".join(f"{k}={params[k]}" for k in keys if k in params)


def _tokens(ctx: AgentContext) -> int:
    return int(ctx.meter.usage.get("experimenter", 0))


def run_experiments(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, features: dict[str, Any],
                    preset: dict[str, Any], ctx: AgentContext,
                    on_experiment: Callable[[Experiment], None],
                    candidate_models: list[str] | None = None) -> Screening:
    log: list[Experiment] = []
    n_folds = len(set(folds))

    def record(**kw) -> Experiment:
        exp = Experiment(id=len(log) + 1, **kw)
        log.append(exp)
        on_experiment(exp)
        return exp

    # --- step 2: baselines on the same folds -----------------------------------------------
    baselines: dict[str, dict] = {}
    for kind in BASELINES:
        ctx.emit(f"baseline: {kind}", {})
        b = baseline_run(X, y, folds, features.get("date_columns", []), kind)
        baselines[kind] = b
        m = b["metrics"]
        record(name=f"baseline_{kind}", model=kind, variant="baseline", kind="baseline", params={},
               macro_f1=m["macro_f1"], balanced_accuracy=m["balanced_accuracy"], weighted_f1=m["weighted_f1"],
               fold_macro_f1=[round(f, 4) for f in b["fold_macro_f1"]],
               fold_macro_f1_std=round(float(np.std(b["fold_macro_f1"])), 4), seconds=b["seconds"], kept=False,
               comment=f"{BASELINE_LABEL[kind]} on the same folds")
    dummy, tree = baselines["dummy"]["metrics"]["macro_f1"], baselines["decision_tree"]["metrics"]["macro_f1"]
    ctx.decide("experimenter", "Baselines on the same folds", f"Dummy {dummy:.4f}, DecisionTree {tree:.4f}",
               rationale=[f"{n_folds} fixed folds, identical to every candidate below",
                          "Dummy = lower bound: a candidate below it has not learned anything",
                          "DecisionTree from the brief = G4 bar: the deployed model must reach it (≥)"],
               source="metrics")

    # --- step 3: screening plan -------------------------------------------------------------
    names = candidate_models or [e.name for e in load_catalog()]
    planned, unknown = plan_candidates(names, preset, ctx.seed)
    limit = preset.get("max_models")
    skipped = planned[limit:] if limit else []
    planned = planned[:limit] if limit else planned
    if not planned:
        raise RuntimeError(f"no screenable model among candidate_models {names}")
    ctx.decide("experimenter", "Plan candidate screening",
               f"screen {len(planned)} model(s) cheap → expensive on {n_folds} fixed folds",
               rationale=["candidates come from task_spec.candidate_models (prefiltered by hard constraints)",
                          "default params plus rare-class settings: balanced class weights, LightGBM "
                          "min_child_samples 5, native categoricals for tree models",
                          f"the top {TOP_K} by CV Macro-F1 go on to tuning; the best one is deployed"]
               + [f"#{i + 1} {c.name} ({c.entry.speed}, {c.variant} variant): {_short(c.params)}"
                  for i, c in enumerate(planned)],
               alternatives=[(n, "not in the model catalog") for n in unknown]
               + [(c.name, f"outside the preset's limit of {limit} model(s)") for c in skipped],
               source="rules")

    # --- screening loop ---------------------------------------------------------------------
    results: list[CVResult] = []
    best: CVResult | None = None
    for i, cand in enumerate(planned):
        if best is not None and ctx.over_time():
            ctx.decide("orchestrator", "Time budget: stop experiments", f"skip {len(planned) - i} remaining model(s)",
                       rationale=[ctx.time_note(), f"best so far: {best.model} Macro-F1 {best.metrics['macro_f1']:.4f}",
                                  "hard budget: keep and deploy the best model found so far"],
                       alternatives=[(c.name, "time budget exhausted") for c in planned[i:]], source="rules")
            break
        short = ctx.max_seconds is not None and \
            ctx.max_seconds - ctx.elapsed() < SLOW_MIN_BUDGET_SHARE * ctx.max_seconds
        if best is not None and cand.entry.speed == "slow" and short:
            ctx.decide("experimenter", f"Keep or discard {cand.name}", "skip (time budget)",
                       rationale=[ctx.time_note(), f"{cand.name} is a slow model (catalog speed) and could overrun the "
                                  f"hard budget: slow models start only with ≥ {SLOW_MIN_BUDGET_SHARE:.0%} of it left",
                                  f"best so far: {best.model} Macro-F1 {best.metrics['macro_f1']:.4f}"],
                       source="rules")
            continue
        ctx.emit(f"screening {i + 1}/{len(planned)}: {cand.name}", {"params": cand.params, "variant": cand.variant})
        tokens0 = _tokens(ctx)
        try:
            res = train_cv(X, y, folds, cand.params, features, seed=ctx.seed, variant=cand.variant,
                           estimator=cand.estimator())
        except Exception as e:  # a broken optional model must not end the run
            ctx.decide("experimenter", f"Keep or discard {cand.name}", "discard (failed)",
                       rationale=[f"training raised {type(e).__name__}: {str(e)[:200]}",
                                  "screening continues with the remaining models"], source="metrics")
            continue
        res.model = cand.name
        results.append(res)
        f1 = res.metrics["macro_f1"]
        kept = best is None or f1 > best.metrics["macro_f1"]
        notes = []
        if f1 < dummy:
            notes.append(f"below the Dummy baseline ({dummy:.4f}): the model did not learn on these folds "
                         "(check for divergence or too few iterations); never deployed while another model is better")
        elif f1 < tree:
            notes.append(f"below the DecisionTree baseline ({tree:.4f})")
        exp = record(name=cand.name, model=cand.name, variant=cand.variant, kind="candidate", params=cand.params,
                     macro_f1=f1, balanced_accuracy=res.metrics["balanced_accuracy"],
                     weighted_f1=res.metrics["weighted_f1"],
                     fold_macro_f1=[round(f, 4) for f in res.fold_macro_f1],
                     fold_macro_f1_std=round(float(np.std(res.fold_macro_f1)), 4), seconds=res.seconds, kept=kept,
                     tokens=_tokens(ctx) - tokens0, comment="; ".join(notes))
        prev = best.metrics["macro_f1"] if best is not None else None
        ctx.decide("experimenter", f"Keep or discard #{exp.id} {cand.name}", "keep" if kept else "discard",
                   rationale=[f"Macro-F1 {f1:.4f} ± {exp.fold_macro_f1_std:.4f} across folds, {exp.seconds}s "
                              f"({cand.variant} variant)",
                              "first candidate becomes the reference" if prev is None
                              else f"{'beats' if kept else 'does not beat'} best so far ({prev:.4f})",
                              f"vs baselines: Dummy {dummy:.4f}, DecisionTree {tree:.4f}"] + notes,
                   source="metrics")
        if kept:
            best = res
    if best is None:
        raise RuntimeError("every screened model failed")

    top = top_k(results)
    ctx.decide("experimenter", f"Screening result: top {len(top)}", ", ".join(r.model for r in top),
               rationale=[f"{r.model}: Macro-F1 {r.metrics['macro_f1']:.4f}, {r.seconds}s" for r in results]
               + [f"top {TOP_K} go on to tuning; {best.model} is deployed until tuning exists",
                  f"best vs DecisionTree baseline: {best.metrics['macro_f1']:.4f} vs {tree:.4f}"],
               source="metrics")
    return Screening(best=best, top=top, baselines=baselines, log=log)
