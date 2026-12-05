"""Phase 5 steps 6-7: success criterion and Go / No-Go (docs/pipeline.md). Writes ``decision.json``.

Uses artifacts only (``cv_report.json``, the leakage audit, the validator checks, run budget),
never the experimenter's reasoning. Deterministic rules:

- hard leakage (fixed check, validator hard check, near-perfect single column) -> No-Go,
  roll back to ``data_preparation`` and drop the offending columns;
- target metric below the DecisionTree baseline -> No-Go, roll back to ``modeling``;
- otherwise Go. Runtime / token budget overruns are reported but never block: a rollback
  would only spend more of both.

At most ``MAX_ROLLBACKS`` (1) rollback per run; a No-Go after that ships the best model so far.
``cv_report.json`` fields from #30 (``fpr``, ``fold_spread``, ``weakest_classes``, ``baseline_gap``,
``robustness``) are read if present and reported as context; missing = not measured.
"""

from __future__ import annotations

from typing import Any

from src.agents.base import AgentContext
from src.schemas.decision import Criterion, Decision, LeakageAudit, LeakageFinding
from src.schemas.task_spec import TaskSpec

MAX_ROLLBACKS = 1
HARD_VALIDATOR_CHECKS = ("target_not_in_features", "transforms_fit_in_fold")


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def success_criteria(cv_report: dict, spec: TaskSpec, elapsed_s: float | None,
                     tokens_used: int | None) -> list[Criterion]:
    """target metric ≥ baseline, runtime ≤ budget.max_minutes, tokens ≤ budget.max_tokens."""
    key = spec.metric.primary
    best = _num((cv_report.get("metrics") or {}).get(key))
    base = _num((cv_report.get("baseline") or {}).get(key))
    if best is not None and base is not None:
        target = Criterion(name="target_metric", status="met" if best >= base else "not_met",
                           detail=f"{key} {best:.4f} vs DecisionTree {base:.4f} ({spec.success_criterion})")
    else:
        target = Criterion(name="target_metric", status="not_measured",
                           detail=f"{key} or its baseline missing from cv_report.json")
    limit_s = spec.budget.max_minutes * 60
    runtime = (Criterion(name="runtime", status="not_measured", detail="no phase timings")
               if elapsed_s is None else
               Criterion(name="runtime", status="met" if elapsed_s <= limit_s else "not_met",
                         detail=f"{elapsed_s:.0f}s of {limit_s:.0f}s compute budget"))
    tokens = (Criterion(name="tokens", status="not_measured", detail="no token count")
              if tokens_used is None else
              Criterion(name="tokens", status="met" if tokens_used <= spec.budget.max_tokens else "not_met",
                        detail=f"{tokens_used:,} of {spec.budget.max_tokens:,} tokens"))
    return [target, runtime, tokens]


def report_context(cv_report: dict) -> dict[str, Any]:
    """#30 fields, defensively: whatever shape they have, missing -> None (not measured)."""
    fpr = cv_report.get("fpr")
    rob = cv_report.get("robustness")
    return {
        "fpr_macro": _num(fpr.get("macro")) if isinstance(fpr, dict) else None,
        "fold_spread": cv_report.get("fold_spread"),
        "weakest_classes": cv_report.get("weakest_classes"),
        "baseline_gap": cv_report.get("baseline_gap"),
        "robustness_macro_f1": _num((rob.get("metrics") or {}).get("macro_f1")) if isinstance(rob, dict) else None,
    }


def decide_go(audit: LeakageAudit, criteria: list[Criterion], validator_checks: dict[str, bool],
              rollbacks_used: int, cv_report: dict | None = None) -> Decision:
    findings = list(audit.findings) + [
        LeakageFinding(source="validator_check", severity="hard", detail=f"validator check failed: {k}")
        for k in HARD_VALIDATOR_CHECKS if validator_checks.get(k) is False]
    hard = [f for f in findings if f.severity == "hard"]
    target = next((c for c in criteria if c.name == "target_metric"), None)
    drop: list[str] = []
    if hard:
        phase, reason = "data_preparation", "leakage: " + "; ".join(f.detail for f in hard)
        drop = sorted({f.feature for f in hard if f.source == "single_feature" and f.feature})
    elif target is not None and target.status == "not_met":
        phase, reason = "modeling", f"below baseline: {target.detail}"
    else:
        missed = [c.name for c in criteria if c.status == "not_met"]
        reason = "no leakage, target metric " + (target.status.replace("_", " ") if target else "not measured")
        reason += f"; over budget ({', '.join(missed)}), reported only" if missed else ""
        return Decision(verdict="go", action="deploy", reason=reason, criteria=criteria,
                        leakage_findings=findings, context=report_context(cv_report or {}),
                        rollbacks_used=rollbacks_used)
    if rollbacks_used >= MAX_ROLLBACKS:
        return Decision(verdict="no_go", action="ship_best_so_far", rollback_phase=None,
                        reason=f"{reason} (rollback already used {rollbacks_used}×: shipping the best model so far)",
                        criteria=criteria, leakage_findings=findings, context=report_context(cv_report or {}),
                        rollbacks_used=rollbacks_used)
    return Decision(verdict="no_go", action="rollback", rollback_phase=phase, reason=reason, drop_features=drop,
                    criteria=criteria, leakage_findings=findings, context=report_context(cv_report or {}),
                    rollbacks_used=rollbacks_used)


def log_decision(d: Decision, ctx: AgentContext) -> None:
    ctx.decide("validator", "Go / No-Go",
               {"deploy": "Go", "rollback": f"No-Go → back to {d.rollback_phase}",
                "ship_best_so_far": "No-Go → ship best model so far"}[d.action],
               rationale=[d.reason] + [f"{c.name}: {c.status.replace('_', ' ')} ({c.detail})" for c in d.criteria]
               + ([f"drop on rollback: {', '.join(d.drop_features)}"] if d.drop_features else [])
               + [f"rollbacks used: {d.rollbacks_used} of {MAX_ROLLBACKS}"],
               inputs={k: v for k, v in d.context.items() if v is not None}, source="rules")
