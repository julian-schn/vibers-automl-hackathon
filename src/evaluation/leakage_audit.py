"""Phase 5 step 4: leakage audit (docs/pipeline.md). Writes ``leakage_audit.json``.

Three parts:
(a) the shared fixed checks from ``src.features.checks.leakage_checks`` (same as gate G3);
(b) single-feature signal: each raw input column alone predicts the target out of fold
    (value -> majority label learned on the training folds, numerics in quantile bins).
    No model refit, so this is a cheap, model-free proxy for feature importance:
    - ``NEAR_PERFECT`` (oof accuracy ≥ 0.99) on a single column = hard leakage (a target copy);
    - ``SHARE`` (one column carries ≥ 60 % of all single-column lift, with lift ≥ 0.2) = suspect;
(c) LLM review of ``feature_set.json`` names/origins by the validator agent; fallback = no findings.
    LLM findings are only ever "suspect": a No-Go never rests on an LLM opinion alone.

Catches what G3 misses: G3 compares transformed values with the label *strings*, so a numerically
re-encoded target copy (A->0, B->1, ...) passes G3 but scores ~1.0 here.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base import AgentContext, try_llm
from src.features.checks import leakage_checks
from src.schemas.decision import FeatureSignal, LeakageAudit, LeakageFinding, LeakageReview

NEAR_PERFECT = 0.99   # single-column oof accuracy at or above this = target copy
SHARE = 0.60          # one column's share of the summed single-column lift ...
MIN_LIFT = 0.20       # ... flagged only if its lift over the majority class is also this large
N_BINS = 10           # quantile bins for numeric columns with more distinct values
TOP_SIGNALS = 10      # signals kept in the artifact
MAX_REVIEW_FEATURES = 200

SYSTEM = (
    "You audit a tabular classification feature set for target leakage. You get the target name and the "
    "list of model features with their origin (raw column or derived). Flag only features whose name or "
    "origin suggests they copy the target, are computed from it, or are only known after the outcome. "
    "Do not flag ordinary predictors. Give a one-sentence reason each. An empty list is a valid answer."
)


def _keys(tr: pd.Series, va: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Lookup keys: quantile bins (edges from the training fold) for rich numerics, else the value as text."""
    if pd.api.types.is_numeric_dtype(tr) and tr.nunique() > N_BINS:
        edges = np.unique(np.nanquantile(tr.to_numpy(dtype=float), np.linspace(0, 1, N_BINS + 1)))[1:-1]
        bins = lambda s: np.where(s.isna(), -1, np.digitize(s.to_numpy(dtype=float), edges)).astype(str)  # noqa: E731
        return bins(tr), bins(va)
    return tr.astype(str).fillna("<NA>").to_numpy(), va.astype(str).fillna("<NA>").to_numpy()


def single_feature_signal(X: pd.DataFrame, y: pd.Series, folds: np.ndarray) -> list[FeatureSignal]:
    """Out-of-fold accuracy of a value -> majority-label lookup per column, sorted by lift (desc)."""
    y = y.astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True)
    folds = np.asarray(folds)
    majority = float(y.value_counts(normalize=True).iloc[0])
    raw: list[tuple[str, float, float]] = []
    for col in X.columns:
        hits = 0
        for k in np.unique(folds):
            tr, va = folds != k, folds == k
            k_tr, k_va = _keys(X.loc[tr, col], X.loc[va, col])
            counts = pd.DataFrame({"k": k_tr, "y": y[tr].to_numpy()}).value_counts().reset_index()
            lookup = counts.drop_duplicates("k").set_index("k")["y"]  # value_counts sorts by count desc
            fallback = y[tr].value_counts().index[0]
            pred = pd.Series(k_va).map(lookup).fillna(fallback).to_numpy()
            hits += int((pred == y[va].to_numpy()).sum())
        acc = hits / len(y)
        raw.append((str(col), acc, max(0.0, acc - majority)))
    total = sum(lift for _, _, lift in raw) or 1.0
    out = [FeatureSignal(feature=c, oof_accuracy=round(a, 4), lift=round(lf, 4), share=round(lf / total, 4))
           for c, a, lf in raw]
    return sorted(out, key=lambda s: s.lift, reverse=True)


def _llm_review(target: str, feature_set: dict | None, ctx: AgentContext) -> list[LeakageFinding] | None:
    features = (feature_set or {}).get("features") or []
    if not features:
        return None
    rows = [{"feature": f.get("feature"), "origin": f.get("origin")} for f in features[:MAX_REVIEW_FEATURES]]

    def ask(llm):
        return llm.chat_json(SYSTEM, json.dumps({"target": target, "features": rows}), LeakageReview, ctx.meter)

    review = try_llm("validator", ctx, ask)
    if review is None:
        return None
    known = {r["feature"] for r in rows} | {str(r["origin"]) for r in rows}
    return [LeakageFinding(source="llm_review", feature=s.feature, severity="suspect", detail=s.reason)
            for s in review.suspects if s.feature in known]  # drop names the model invented


def audit_leakage(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, plan: dict[str, Any],
                  feature_set: dict | None, ctx: AgentContext) -> LeakageAudit:
    """Run (a)-(c) on the model inputs (raw columns minus the plan's drops)."""
    fixed = leakage_checks(X, y, folds, plan)
    findings = [LeakageFinding(source="fixed_check", severity="hard", detail=f"fixed check failed: {k}")
                for k, ok in fixed.items() if not ok]
    used = X.drop(columns=[c for c in plan.get("drop", []) if c in X.columns])
    signals = single_feature_signal(used, y, folds)
    for s in signals:
        if s.oof_accuracy >= NEAR_PERFECT:
            findings.append(LeakageFinding(
                source="single_feature", feature=s.feature, severity="hard",
                detail=f"'{s.feature}' alone predicts the target with out-of-fold accuracy {s.oof_accuracy:.3f} "
                       f"(≥ {NEAR_PERFECT}): almost certainly a target copy"))
        elif s.share >= SHARE and s.lift >= MIN_LIFT:
            findings.append(LeakageFinding(
                source="importance_share", feature=s.feature, severity="suspect",
                detail=f"'{s.feature}' carries {s.share:.0%} of all single-column signal "
                       f"(lift {s.lift:.3f} over the majority class): check it is known before the outcome"))
    review = _llm_review(str(y.name), feature_set, ctx)
    findings += review or []
    audit = LeakageAudit(
        fixed_checks=fixed, signals=signals[:TOP_SIGNALS],
        thresholds={"near_perfect_accuracy": NEAR_PERFECT, "importance_share": SHARE, "min_lift": MIN_LIFT,
                    "numeric_bins": N_BINS},
        findings=findings, review_source="llm" if review is not None else "fallback",
        hard_failure=any(f.severity == "hard" for f in findings),
    )
    ctx.decide("validator", "Leakage audit",
               "hard leakage found" if audit.hard_failure else
               f"no hard leakage, {len(findings)} suspect finding(s)",
               rationale=[f"{'✓' if ok else '✕'} fixed check {k}" for k, ok in fixed.items()]
               + [f"{f.severity}: {f.detail}" for f in findings]
               + [f"single-column signal: hard if oof accuracy ≥ {NEAR_PERFECT}, suspect if share ≥ {SHARE:.0%} "
                  f"and lift ≥ {MIN_LIFT}",
                  "feature-set review: LLM (suspects only)" if review is not None
                  else "feature-set review: no LLM, rule checks only"],
               inputs={"columns_audited": used.shape[1]}, source="metrics")
    return audit
