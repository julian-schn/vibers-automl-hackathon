"""Human-readable evaluation_report.md from the validator's CV report (Phase 5)."""

from __future__ import annotations

from src.schemas.experiment import CVReport

LABELS = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced Acc.", "weighted_f1": "Weighted-F1"}


def evaluation_markdown(r: CVReport, target: str) -> str:
    lines = [f"# Evaluation report: `{target}`", "",
             "Out-of-fold scores, recomputed by the validator from the Phase 4 artifacts "
             "with `baseline/evaluate.py`.", "",
             "| Metric | Selected model | DecisionTree baseline | Gap |", "|---|---|---|---|"]
    for k, name in LABELS.items():
        base = r.baseline.get(k)
        gap = r.baseline_gap.get(k)
        lines.append(f"| {name} | {r.metrics[k]:.4f} | {'' if base is None else f'{base:.4f}'} | "
                     f"{'' if gap is None else f'{gap:+.4f}'} |")
    if r.fpr:
        lines.append(f"| Macro FPR (lower is better) | {r.fpr['macro']:.4f} | | |")
    if r.recomputed:
        ok = "matches" if r.recomputed["matches"] else "**does not match**"
        lines += ["", f"Recomputed numbers {ok} Phase 4 (max diff {r.recomputed['max_abs_diff']:.6f})."]
    if r.fold_spread:
        s = r.fold_spread
        lines += ["", "## Stability", "",
                  f"Macro-F1 over folds: {s['mean']:.4f} ± {s['std']:.4f} (min {s['min']:.4f}, max {s['max']:.4f})."]
    if r.robustness:
        rb = r.robustness
        drop = r.metrics["macro_f1"] - rb["metrics"]["macro_f1"]
        lines.append(f"Grouped CV on `{rb['group_column']}` ({rb['n_splits']} folds): Macro-F1 "
                     f"{rb['metrics']['macro_f1']:.4f}, drop {drop:.4f}.")
    if r.weakest_classes:
        lines += ["", "## Weakest classes", "", "| Class | F1 | Recall | FPR | Support |", "|---|---|---|---|---|"]
        lines += [f"| {w['label']} | {w['f1']:.3f} | {w['recall']:.3f} | {w['fpr']:.4f} | {w['support']} |"
                  for w in r.weakest_classes]
    if r.fpr:
        lines += ["", "## False positive rate per class", "", "FPR = FP / (FP + TN).", "",
                  "| Class | FPR |", "|---|---|"]
        lines += [f"| {c} | {v:.4f} |" for c, v in sorted(r.fpr["per_class"].items(), key=lambda kv: -kv[1])]
    if r.checks:
        lines += ["", "## Validator checks", ""] + [f"- {'✓' if ok else '✕'} {k.replace('_', ' ')}"
                                                      for k, ok in r.checks.items()]
    return "\n".join(lines) + "\n"
