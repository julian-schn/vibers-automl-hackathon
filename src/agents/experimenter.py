"""Phase 4 agent (steps 1-4): baselines, then screen the prefiltered portfolio on fixed folds.

1. Baselines: Dummy (most frequent class) + the brief's DecisionTree, same folds.
2. Screening: every model in ``task_spec.candidate_models`` with default params, cheap ->
   expensive (catalog ``speed``), each on its pipeline variant (``src/models/portfolio.py``).
3. The top 2 by CV Macro-F1 go on to ``tune_and_select`` (#16, steps 5-7): Optuna tuning,
   mean ensemble of the top 2 if better, then one per-class weight vector if it helps held-out.

Every run (baselines included) is one line in experiments.jsonl. An LLM step can later
propose the next config by reading that file.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.agents.base import AgentContext, try_llm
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
               + [f"top {TOP_K} go on to tuning, ensemble and the weight vector",
                  f"best vs DecisionTree baseline: {best.metrics['macro_f1']:.4f} vs {tree:.4f}"],
               source="metrics")
    return Screening(best=best, top=top, baselines=baselines, log=log)


# ============================== Phase 4 steps 5-7 (#16) ==============================
# Tuning of the top 2 (Optuna, fixed trials), ensemble of the top 2 (only if better), then one
# per-class weight vector on the selected OOF probabilities (only if it helps on held-out folds).

TUNING_MENU = {
    "split_equal": "split the trials equally over the top 2 (rule fallback)",
    "favor_first": "two thirds of the trials to #1, one third to #2",
    "only_first": "all trials to #1",
    "only_second": "all trials to #2",
}

TUNING_SYSTEM = (
    "You are the experimenter of an AutoML run. Screening found the top 2 models (Macro-F1 across folds, "
    "seconds per CV run). Decide how to spend a fixed number of hyperparameter-tuning trials. Pick exactly one "
    f"option from this menu: {json.dumps(TUNING_MENU)}. Prefer the model with more headroom; a model that is "
    "much slower costs more of the time budget per trial. Give a one-sentence reason."
)


class TuningPlan(BaseModel):
    choice: Literal["split_equal", "favor_first", "only_first", "only_second"]
    reason: str = ""


def split_trials(choice: str, n: int, k: int) -> list[int]:
    if k <= 1:
        return [n][:k]
    return {"split_equal": [n - n // 2, n // 2], "favor_first": [n - n // 3, n // 3],
            "only_first": [n, 0], "only_second": [0, n]}[choice]


@dataclass
class Selection:
    """Final Phase 4 choice: one model or the mean of two, plus an optional weight vector."""
    members: list[CVResult]
    oof_proba: np.ndarray                # unweighted (mean of members)
    oof_pred: np.ndarray                 # final labels: argmax(p * w)
    classes: list[str]
    metrics: dict[str, float]
    per_class: dict[str, dict]
    fold_macro_f1: list[float]
    weights: list[float] | None = None   # per class, order = classes; None = plain argmax
    history: dict[str, Any] = field(default_factory=dict)

    @property
    def is_ensemble(self) -> bool:
        return len(self.members) > 1

    @property
    def class_weights(self) -> dict[str, float] | None:
        return None if self.weights is None else dict(zip(self.classes, self.weights))


def _plan_trials(screening: Screening, n_trials: int, ctx: AgentContext) -> tuple[list[int], str, str]:
    top = screening.top
    if len(top) < 2:
        return split_trials("split_equal", n_trials, len(top)), "split_equal", "only one screened model"
    view = {"n_trials": n_trials, "seconds_left": None if ctx.max_seconds is None
            else round(ctx.max_seconds - ctx.elapsed()),
            "top": [{"rank": i + 1, "model": r.model, "macro_f1": round(r.metrics["macro_f1"], 4),
                     "fold_std": round(float(np.std(r.fold_macro_f1)), 4), "seconds": r.seconds}
                    for i, r in enumerate(top)]}

    def ask(llm):
        return llm.chat_json(TUNING_SYSTEM, json.dumps(view), TuningPlan, ctx.meter)

    plan = try_llm("experimenter", ctx, ask)
    if plan is None:
        return split_trials("split_equal", n_trials, 2), "split_equal", "rule fallback: equal split"
    return split_trials(plan.choice, n_trials, 2), plan.choice, plan.reason or "no reason given"


def _final(members: list[CVResult], y: pd.Series, folds: np.ndarray, w: np.ndarray | None) -> dict[str, Any]:
    """Score the mean of ``members`` (optionally weighted) with the official evaluator."""
    from src.evaluation.score import score
    from src.models.weights import weighted_argmax

    classes = members[0].classes
    proba = np.mean([m.oof_proba for m in members], axis=0)
    pred = np.array(classes)[weighted_argmax(proba, w)]
    y = y.astype(str).reset_index(drop=True)
    res = score(y, pred)
    folds_f1 = [score(y[folds == k], pred[folds == k])["metrics"]["macro_f1"] for k in sorted(set(folds))]
    return {"proba": proba, "pred": pred, "metrics": res["metrics"], "per_class": res["per_class"],
            "fold_macro_f1": folds_f1}


def tune_and_select(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, features: dict[str, Any],
                    preset: dict[str, Any], ctx: AgentContext, screening: Screening,
                    on_experiment: Callable[[Experiment], None]) -> Selection:
    from src.models.portfolio import catalog_entry, variant_for
    from src.models.tuning import TUNABLE, tune
    from src.models.weights import confirm_weights

    log = screening.log

    def record(**kw) -> Experiment:
        exp = Experiment(id=len(log) + 1, **kw)
        log.append(exp)
        on_experiment(exp)
        return exp

    def over(what: str, best_note: str) -> bool:
        if not ctx.over_time():
            return False
        ctx.decide("orchestrator", f"Time budget: skip {what}", "keep the best so far",
                   rationale=[ctx.time_note(), best_note, "hard budget: no new experiment starts after it"],
                   source="rules")
        return True

    top = list(screening.top)
    history: dict[str, Any] = {"screening": {r.model: round(r.metrics["macro_f1"], 4) for r in top}}

    # --- step 5: tuning -------------------------------------------------------------------
    n_trials = int(preset.get("tune_trials", 0) or 0)
    tuned = list(top)
    if n_trials <= 0:
        ctx.decide("experimenter", "Tuning", "skip (tune_trials = 0 in this preset)", source="rules")
    elif any(r.model in TUNABLE for r in top) and not over(
            "tuning", f"best screened: {top[0].model} {top[0].metrics['macro_f1']:.4f}"):
        tokens0 = _tokens(ctx)
        split, choice, why = _plan_trials(screening, n_trials, ctx)
        tokens = {"plan": _tokens(ctx) - tokens0}
        ctx.decide("experimenter", "Split the tuning trials", ", ".join(f"{r.model}: {n}" for r, n in zip(top, split)),
                   rationale=[f"{n_trials} trials (preset tune_trials), Optuna TPE seed {ctx.seed}, same folds",
                              f"choice '{choice}': {TUNING_MENU[choice]}", why],
                   alternatives=[(k, v) for k, v in TUNING_MENU.items() if k != choice], source="rules")
        for i, (res, n) in enumerate(zip(top, split)):
            if n <= 0 or res.model not in TUNABLE:
                continue
            if over(f"tuning of {res.model}", f"keeping {res.model} at Macro-F1 {res.metrics['macro_f1']:.4f}"):
                break
            base = res.metrics["macro_f1"]
            ctx.emit(f"tuning {res.model}: {n} trial(s)", {"model": res.model, "n_trials": n})
            state = {"best": base}

            def on_trial(num: int, r: CVResult, _model=res.model, _base=base, _state=state) -> None:
                f1 = r.metrics["macro_f1"]
                kept = f1 > _state["best"]
                _state["best"] = max(_state["best"], f1)
                record(name=f"{_model}_trial{num}", model=_model, variant=r.variant, kind="tuning", params=r.params,
                       macro_f1=f1, balanced_accuracy=r.metrics["balanced_accuracy"],
                       weighted_f1=r.metrics["weighted_f1"], fold_macro_f1=[round(f, 4) for f in r.fold_macro_f1],
                       fold_macro_f1_std=round(float(np.std(r.fold_macro_f1)), 4), seconds=r.seconds, kept=kept,
                       tokens=tokens.pop("plan", 0), comment=f"Optuna trial {num}; screening default {_base:.4f}")

            left = None if ctx.max_seconds is None else max(ctx.max_seconds - ctx.elapsed(), 1.0)
            out = tune(res.model, variant_for(catalog_entry(res.model)), res.params, X, y, folds, features, n,
                       preset, seed=ctx.seed, timeout=left, should_stop=ctx.over_time, on_trial=on_trial)
            best_trial = out.best
            better = best_trial is not None and best_trial.metrics["macro_f1"] > base
            if better:
                tuned[i] = best_trial
            after = tuned[i].metrics["macro_f1"]
            ctx.decide("experimenter", f"Tune {res.model}",
                       f"{'tuned params' if better else 'keep screening defaults'} (Macro-F1 {base:.4f} → {after:.4f})",
                       rationale=[f"{len(out.trials)} of {n} trial(s) on the same folds, objective CV Macro-F1",
                                  f"best trial {best_trial.metrics['macro_f1']:.4f}" if best_trial
                                  else "no trial finished",
                                  "kept only if it beats the screening default"]
                       + (["stopped early by the time budget (emergency brake)"] if out.stopped else []),
                       inputs={"before": round(base, 4), "after": round(after, 4)}, source="metrics")
        tuned.sort(key=lambda r: -r.metrics["macro_f1"])  # stable: ties keep screening order
    history["tuned"] = {r.model: round(r.metrics["macro_f1"], 4) for r in tuned}

    # --- step 7: ensemble of the top 2 (before the weights, so w is fit on the final probabilities)
    members = [tuned[0]]
    single = _final(members, y, folds, None)
    best_f1 = single["metrics"]["macro_f1"]
    if len(tuned) > 1 and not over("ensemble", f"keeping {tuned[0].model} at Macro-F1 {best_f1:.4f}"):
        ens = _final(tuned[:2], y, folds, None)
        ens_f1 = ens["metrics"]["macro_f1"]
        keep = ens_f1 > best_f1
        secs = round(sum(r.seconds for r in tuned[:2]), 1)
        std_s, std_e = float(np.std(single["fold_macro_f1"])), float(np.std(ens["fold_macro_f1"]))
        record(name="ensemble_top2", model="ensemble", variant="+".join(r.variant for r in tuned[:2]), kind="ensemble",
               params={"members": [r.model for r in tuned[:2]], "combine": "mean of predict_proba"},
               macro_f1=ens_f1, balanced_accuracy=ens["metrics"]["balanced_accuracy"],
               weighted_f1=ens["metrics"]["weighted_f1"], fold_macro_f1=[round(f, 4) for f in ens["fold_macro_f1"]],
               fold_macro_f1_std=round(std_e, 4), seconds=secs, kept=keep,
               comment=f"OOF mean of {tuned[0].model} + {tuned[1].model}; best single {best_f1:.4f}")
        ctx.decide("experimenter", "Ensemble of the top 2",
                   f"{'keep' if keep else 'discard'} (Macro-F1 {best_f1:.4f} → {ens_f1:.4f})",
                   rationale=[f"mean of {tuned[0].model} and {tuned[1].model} OOF probabilities (no stacking)",
                              f"ensemble {ens_f1:.4f} ± {std_e:.4f} vs best single {tuned[0].model} "
                              f"{best_f1:.4f} ± {std_s:.4f} across folds",
                              f"runtime: deployment refits both models (CV {secs}s vs {tuned[0].seconds}s)",
                              "kept only if the OOF Macro-F1 beats the best single model"],
                   inputs={"before": round(best_f1, 4), "after": round(ens_f1, 4)}, source="metrics")
        history["ensemble"] = round(ens_f1, 4)
        if keep:
            members, single = tuned[:2], ens

    # --- step 6: weight vector on the selected probabilities ------------------------------
    classes = members[0].classes
    y_idx = y.astype(str).reset_index(drop=True).map({c: i for i, c in enumerate(classes)}).to_numpy()
    conf = confirm_weights(single["proba"], y_idx, folds)
    keep_w = conf["gain"] > 0
    ctx.decide("experimenter", "Per-class weight vector",
               f"{'keep' if keep_w else 'discard'} (held-out Macro-F1 {conf['before']:.4f} → {conf['heldout']:.4f})",
               rationale=["label = argmax(p · w), one weight per class by coordinate ascent; no thresholds, "
                          "no calibration; probabilities stay unweighted for confidence",
                          "confirmed on other folds: w fit on the remaining folds, scored on the held-out one, "
                          f"gain {conf['gain']:+.4f}",
                          f"in-sample with w on all OOF rows: {conf['in_sample']:.4f} (optimistic, not used to decide)",
                          "kept only if the held-out gain is positive"],
               inputs={"before": round(conf["before"], 4), "after": round(conf["heldout"], 4),
                       "weights": {c: round(float(v), 3) for c, v in zip(classes, conf["weights"])}},
               source="metrics")
    w = conf["weights"] if keep_w else None
    final = _final(members, y, folds, w) if keep_w else single
    history["weights"] = {"before": round(conf["before"], 4), "heldout": round(conf["heldout"], 4), "kept": keep_w}
    history["final"] = round(final["metrics"]["macro_f1"], 4)
    return Selection(members=members, oof_proba=final["proba"], oof_pred=final["pred"], classes=classes,
                     metrics=final["metrics"], per_class=final["per_class"], fold_macro_f1=final["fold_macro_f1"],
                     weights=None if w is None else [round(float(v), 6) for v in w], history=history)
