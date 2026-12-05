"""Phase 6 step 6: ``model_card.md`` per run (issue #34).

Numbers come from the run's artifacts and are filled into ``templates/model_card.md`` with
``str.format``. The optional ``model_card`` LLM agent writes only the 3-sentence summary and the
limits section; the template fallback always works. Every field is read defensively: anything
missing (e.g. a run from before #30/#31) shows "not measured" instead of failing the run.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src import store
from src.agents.base import AgentContext, try_llm
from src.config import ROOT
from src.llm.registry import agent_config

log = logging.getLogger(__name__)

TEMPLATE = ROOT / "templates" / "model_card.md"
NM = "not measured"
LOW_SUPPORT = 30            # classes with fewer training rows are called out as a limit
ROBUSTNESS_DROP = 0.05      # grouped-CV Macro-F1 drop worth a warning
METRICS = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced Accuracy"), ("weighted_f1", "Weighted-F1")]
# optional price fields per agent in configs/agents.yaml (USD per million tokens)
PRICE_IN, PRICE_OUT = "price_input_per_mtok", "price_output_per_mtok"

SYSTEM = (
    "You write the summary and the limits section of a model card for a tabular classifier. Use only the "
    "numbers and facts given; never invent a number. summary: exactly 3 plain sentences for a business "
    "reader (what the model predicts, how good it is against the baseline, whether it was approved). "
    "limits: 3 to 6 short bullet texts on where the model fails or what it assumes (weak or rare classes, "
    "false positives, stability across groups, data assumptions)."
)


class CardText(BaseModel):
    """LLM answer: the only two parts of the card the model_card agent writes."""

    summary: str = Field(description="exactly 3 sentences")
    limits: list[str] = Field(min_length=1, max_length=8, description="one limit per item, no bullet marks")


def write_model_card(run_dir: Path, model_id: str | None, ctx: AgentContext | None = None) -> Path:
    """Render ``<run_dir>/model_card.md`` (+ a copy in the model dir) and return its path."""
    run_dir = Path(run_dir)
    ctx = ctx or AgentContext()
    a = _artifacts(run_dir)
    facts = _facts(a, model_id, run_dir.name)
    fallback = CardText(summary=_summary(facts), limits=_limits(a))
    text = try_llm("model_card", ctx, lambda llm: llm.chat_json(SYSTEM, json.dumps(facts, default=str),
                                                               CardText, ctx.meter))
    source = "llm" if text is not None else "template"
    text = text or fallback
    card = TEMPLATE.read_text().format(
        model_id=model_id or NM, run_id=run_dir.name, created=store.now().strftime("%Y-%m-%d %H:%M UTC"),
        text_source="summary and limits by the model_card LLM agent, numbers from the run artifacts"
        if source == "llm" else "template (no LLM)",
        summary=text.summary.strip(), task=_task(a), model=_model(a), scores=_scores(a), fpr=_fpr(a),
        stability=_stability(a), weakest=_weakest(a), runtime=_runtime(a), tokens=_tokens(a, ctx),
        decision=_decision(a), limits=_bullets(text.limits), predict=_predict(model_id, a),
    )
    out = run_dir / "model_card.md"
    out.write_text(card)
    if model_id:
        mdir = store.model_dir(model_id)
        mdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, mdir / "model_card.md")
    ctx.decide("model_card", "Write the model card", f"model_card.md ({source} text)",
               rationale=["numbers are copied from cv_report.json, best_model.json, decision.json, run_state.json",
                          "the LLM writes only the summary and the limits; missing fields read 'not measured'"
                          if source == "llm" else "summary and limits from the template rules (no LLM)"],
               inputs={"path": str(out), "model_id": model_id}, source="rules")
    return out


# ---------- reading ----------
def _load(path: Path) -> dict[str, Any]:
    """JSON / YAML file as a dict; {} if missing or unreadable (never fail the deployment)."""
    try:
        if not path.exists():
            return {}
        obj = store.read_yaml(path) if path.suffix in (".yaml", ".yml") else store.read_json(path)
        return obj if isinstance(obj, dict) else {}
    except Exception as e:  # corrupt artifact: the card says "not measured" for its fields
        log.warning("model card: cannot read %s: %s", path.name, e)
        return {}


def _artifacts(d: Path) -> dict[str, dict[str, Any]]:
    run = _load(d / store.RUN_STATE) or _load(d / store.LEGACY_RUN_STATE)
    return {"spec": _load(d / "task_spec.yaml"), "best": _load(d / "best_model.json"),
            "cv": _load(d / "cv_report.json"), "decision": _load(d / "decision.json"), "run": run}


def _num(x: Any, fmt: str = ".4f") -> str:
    return format(x, fmt) if isinstance(x, (int, float)) and not isinstance(x, bool) else NM


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i.strip().lstrip('-* ').strip()}" for i in items if i and i.strip()) or f"- {NM}"


def _metrics(a: dict) -> dict[str, Any]:
    return a["cv"].get("metrics") or a["best"].get("metrics") or {}


# ---------- sections ----------
def _task(a: dict) -> str:
    spec = a["spec"]
    budget = spec.get("budget") or {}
    metric = (spec.get("metric") or {}).get("primary", "macro_f1")
    return _bullets([
        f"Type: {spec.get('task_type', NM)}; target column: `{spec.get('target', NM)}`; "
        f"id column: `{spec.get('id_column') or 'none'}`",
        f"Primary metric: {metric}; success criterion: {spec.get('success_criterion', NM)}",
        f"Budget: preset {budget.get('preset', NM)}, {budget.get('max_minutes', NM)} min, "
        f"{budget.get('max_tokens', NM)} tokens, {budget.get('hardware', NM)}",
    ])


def _model(a: dict) -> str:
    best = a["best"]
    if not best:
        return f"- {NM}"
    members = best.get("members") or []
    if best.get("model") == "ensemble" or len(members) > 1:
        lines = ["Ensemble: mean of the class probabilities of " + ", ".join(
            f"{m.get('model', '?')} ({m.get('variant', '?')}, CV Macro-F1 {_num(m.get('macro_f1'))})" for m in members)]
    else:
        lines = [f"{best.get('model', NM)} ({best.get('variant', 'tree')} variant), params "
                 f"`{json.dumps(best.get('params') or {}, sort_keys=True)}`"]
    w = best.get("class_weights")
    if isinstance(w, dict) and w:
        lines.append("Class weights (label = argmax p · w): " + ", ".join(f"{k} {_num(v, '.2f')}" for k, v in w.items()))
    else:
        lines.append("Class weights: none (label = argmax of the probabilities)")
    sel = best.get("selection")
    if isinstance(sel, list) and sel:
        lines.append(f"Selection: {len(sel)} step(s) logged in best_model.json `selection`")
    return _bullets(lines)


def _scores(a: dict) -> str:
    m, base = _metrics(a), a["cv"].get("baseline") or (a["best"].get("baselines") or {}).get("decision_tree") or {}
    gap = a["cv"].get("baseline_gap") or {}
    rows = ["| Metric | Model | DecisionTree baseline | Gap |", "| --- | --- | --- | --- |"]
    for k, label in METRICS:
        g = gap.get(k, m[k] - base[k] if isinstance(m.get(k), (int, float)) and isinstance(base.get(k), (int, float))
                    else None)
        rows.append(f"| {label} | {_num(m.get(k))} | {_num(base.get(k))} | {_num(g, '+.4f')} |")
    return "\n".join(rows)


def _fpr(a: dict) -> str:
    fpr = a["cv"].get("fpr")
    if not isinstance(fpr, dict):
        return f"- {NM}"
    per = fpr.get("per_class") or {}
    top = sorted(((k, v) for k, v in per.items() if isinstance(v, (int, float))), key=lambda kv: -kv[1])[:3]
    return _bullets([f"Macro FPR (FP / (FP + TN), mean over classes): {_num(fpr.get('macro'))}",
                     "Highest per class: " + (", ".join(f"{k} {v:.4f}" for k, v in top) or NM)])


def _stability(a: dict) -> str:
    cv, best = a["cv"], a["best"]
    sp = cv.get("fold_spread")
    if isinstance(sp, dict):
        spread = (f"Macro-F1 over CV folds: {_num(sp.get('mean'))} ± {_num(sp.get('std'))} "
                  f"(min {_num(sp.get('min'))}, max {_num(sp.get('max'))})")
    elif best.get("fold_macro_f1"):
        f = [x for x in best["fold_macro_f1"] if isinstance(x, (int, float))]
        spread = f"Macro-F1 per CV fold: {', '.join(f'{x:.4f}' for x in f)}" if f else f"Fold spread: {NM}"
    else:
        spread = f"Fold spread: {NM}"
    rob = cv.get("robustness")
    if isinstance(rob, dict):
        r = (rob.get("metrics") or {}).get("macro_f1")
        main = _metrics(a).get("macro_f1")
        drop = f", drop {main - r:+.4f}" if isinstance(r, (int, float)) and isinstance(main, (int, float)) else ""
        robust = (f"Robustness (folds grouped by `{rob.get('group_column', '?')}`): Macro-F1 {_num(r)}{drop}")
    else:
        robust = f"Robustness check (grouped CV): {NM}"
    return _bullets([spread, robust])


def _weakest(a: dict) -> str:
    weak = a["cv"].get("weakest_classes") or []
    if not weak:
        per = a["cv"].get("per_class") or {}
        weak = [{"label": k, **v} for k, v in sorted(per.items(), key=lambda kv: (kv[1].get("f1", 1), kv[0]))[:3]]
    if not weak:
        return f"- {NM}"
    rows = ["| Class | F1 | Recall | FPR | Support |", "| --- | --- | --- | --- | --- |"]
    rows += [f"| {w.get('label', '?')} | {_num(w.get('f1'))} | {_num(w.get('recall'))} | {_num(w.get('fpr'))} | "
             f"{_num(w.get('support'), '.0f')} |" for w in weak]
    return "\n".join(rows)


def _runtime(a: dict) -> str:
    t = a["run"].get("phase_timings") or {}
    if not t:
        return f"- {NM}"
    lines = [f"{p}: {_num(s, '.1f')} s" for p, s in t.items()]
    total = sum(v for v in t.values() if isinstance(v, (int, float)))
    return _bullets(lines + [f"total compute: {total:.1f} s (waiting at human gates not counted; "
                             "deployment until the card was written)"])


def _token_split(a: dict, ctx: AgentContext) -> dict[str, dict[str, int]]:
    """{agent: {prompt, completion}} over all phases; live meter first, else run_state.json."""
    by_phase = ctx.meter.snapshot() or a["run"].get("tokens_by_phase") or {}
    out: dict[str, dict[str, int]] = {}
    for agents in by_phase.values():
        for agent, c in (agents or {}).items():
            slot = out.setdefault(agent, {"prompt": 0, "completion": 0})
            slot["prompt"] += int(c.get("prompt", 0))
            slot["completion"] += int(c.get("completion", 0))
    if not out:  # older runs: totals only
        out = {k: {"prompt": int(v), "completion": 0} for k, v in (a["run"].get("token_usage") or {}).items()}
    return out


def _price(agent: str) -> tuple[float, float] | None:
    try:
        cfg = agent_config(agent)
    except Exception:
        return None
    pi, po = cfg.get(PRICE_IN), cfg.get(PRICE_OUT)
    if isinstance(pi, (int, float)) and isinstance(po, (int, float)):
        return float(pi), float(po)
    return None


def _tokens(a: dict, ctx: AgentContext) -> str:
    split = _token_split(a, ctx)
    if not split:
        return "- No LLM tokens used (rule-based fallbacks, or no LLM configured)\n- Cost estimate: no price configured"
    rows = ["| Agent | Prompt | Completion | Total | Cost (USD) |", "| --- | --- | --- | --- | --- |"]
    cost, priced = 0.0, 0
    for agent, c in sorted(split.items()):
        p = _price(agent)
        est = (c["prompt"] * p[0] + c["completion"] * p[1]) / 1e6 if p else None
        if est is not None:
            cost, priced = cost + est, priced + 1
        rows.append(f"| {agent} | {c['prompt']:,} | {c['completion']:,} | {c['prompt'] + c['completion']:,} | "
                    f"{f'{est:.4f}' if est is not None else 'no price configured'} |")
    total = sum(c["prompt"] + c["completion"] for c in split.values())
    note = (f"Estimated cost: {cost:.4f} USD ({priced} of {len(split)} agents priced via "
            f"`{PRICE_IN}` / `{PRICE_OUT}` in configs/agents.yaml)" if priced
            else f"Cost estimate: no price configured (add `{PRICE_IN}` / `{PRICE_OUT}` to configs/agents.yaml)")
    return "\n".join(rows) + f"\n\nTotal: {total:,} tokens. {note}."


def _decision(a: dict) -> str:
    d = a["decision"]
    if not d:
        return f"- {NM}"
    lines = [f"Verdict: **{str(d.get('verdict', NM)).replace('_', '-').upper()}** "
             f"(action: {d.get('action', NM)}, rollbacks used: {d.get('rollbacks_used', 0)})",
             f"Reason: {d.get('reason', NM)}"]
    lines += [f"{c.get('name', '?')}: {c.get('status', NM)} ({c.get('detail', '')})" for c in d.get("criteria") or []]
    hard = [f for f in d.get("leakage_findings") or [] if f.get("severity") == "hard"]
    if hard:
        lines.append("Hard leakage findings: " + "; ".join(f.get("detail", "?") for f in hard))
    return _bullets(lines)


def _predict(model_id: str | None, a: dict) -> str:
    mid = model_id or "<model_id>"
    target = a["spec"].get("target", "<target>")
    return (f"```bash\npython -m src.predict --model-id {mid} --input data/test_features.csv "
            f"--out outputs/submission.csv\n```\n\n"
            f"Or `POST /predict` with `model_id={mid}`. Input needs the same columns as training (without "
            f"`{target}`); the output has the id column and `{target}`. Labels use the class weight vector, "
            "probabilities stay unweighted.")


# ---------- template text (fallback for the LLM part) ----------
def _facts(a: dict, model_id: str | None, run_id: str) -> dict[str, Any]:
    """Compact numbers for the LLM (no raw rows); None = not measured."""
    cv, best, d = a["cv"], a["best"], a["decision"]
    per = cv.get("per_class") or {}
    return {
        "run_id": run_id, "model_id": model_id, "target": a["spec"].get("target"),
        "model": best.get("model"), "members": [m.get("model") for m in best.get("members") or []],
        "metrics": _metrics(a) or None, "baseline": cv.get("baseline") or None,
        "baseline_gap": cv.get("baseline_gap") or None, "fpr_macro": (cv.get("fpr") or {}).get("macro"),
        "fold_spread": cv.get("fold_spread"), "robustness": cv.get("robustness"),
        "weakest_classes": cv.get("weakest_classes") or None,
        "low_support_classes": {k: v.get("support") for k, v in per.items()
                                if isinstance(v.get("support"), (int, float)) and v["support"] < LOW_SUPPORT} or None,
        "decision": {"verdict": d.get("verdict"), "reason": d.get("reason")} if d else None,
    }


def _summary(f: dict) -> str:
    m, base = f["metrics"] or {}, f["baseline"] or {}
    model = "an ensemble of " + " + ".join(f["members"]) if f["model"] == "ensemble" and f["members"] \
        else (f["model"] or "a classifier")
    s1 = f"This model ({model}) predicts `{f['target'] or 'the target'}` from tabular input rows."
    if isinstance(m.get("macro_f1"), (int, float)):
        vs = (f" against {base['macro_f1']:.4f} for the DecisionTree baseline"
              if isinstance(base.get("macro_f1"), (int, float)) else "")
        s2 = f"Out-of-fold Macro-F1 is {m['macro_f1']:.4f}{vs}."
    else:
        s2 = "Its cross-validated scores were not measured."
    d = f["decision"]
    s3 = (f"The evaluation decided {str(d.get('verdict')).replace('_', '-').upper()}: {d.get('reason') or 'no reason given'}."
          if d and d.get("verdict") else "No Go / No-Go decision was recorded for this run.")
    return " ".join([s1, s2, s3])


def _limits(a: dict) -> list[str]:
    cv = a["cv"]
    per = cv.get("per_class") or {}
    out = []
    low = sorted((k, v["support"]) for k, v in per.items()
                 if isinstance(v.get("support"), (int, float)) and v["support"] < LOW_SUPPORT)
    if low:
        out.append(f"Classes with fewer than {LOW_SUPPORT} training rows: "
                   + ", ".join(f"{k} ({n:.0f})" for k, n in low) + "; their scores are noisy.")
    weak = cv.get("weakest_classes") or []
    if weak:
        out.append("Weakest classes by F1: " + ", ".join(f"{w.get('label')} ({_num(w.get('f1'), '.3f')})" for w in weak)
                   + "; expect more errors there.")
    fpr = (cv.get("fpr") or {}).get("per_class") or {}
    if fpr:
        k, v = max(fpr.items(), key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else -1)
        out.append(f"Highest false positive rate: {k} ({_num(v)}); predictions of {k} are the least trustworthy.")
    rob, main = cv.get("robustness"), _metrics(a).get("macro_f1")
    r = ((rob or {}).get("metrics") or {}).get("macro_f1")
    if isinstance(r, (int, float)) and isinstance(main, (int, float)) and main - r > ROBUSTNESS_DROP:
        out.append(f"Macro-F1 drops by {main - r:.4f} on folds grouped by `{rob.get('group_column')}`: "
                   "groups not seen in training will score lower.")
    if not cv:
        out.append("No cross-validation report was found, so the model's quality is not measured.")
    out.append("Assumes new data has the same columns, types and value formats as the training data, "
               "and comes from the same distribution (scores are out-of-fold on the training data).")
    return out
