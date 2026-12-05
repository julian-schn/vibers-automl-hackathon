"""Phase 1 · Requirements agent: use case + project docs + CSV header -> TaskSpec.

The LLM sees the prompt, the (clipped) project documents and the column names, never data
values. Local rules may compute ``nunique`` to find the ID column; that is never sent.
Step 5 prefilters the model catalog by hard constraints only (configs/model_catalog.yaml).
"""

from __future__ import annotations

import re

from pathlib import Path

from pydantic import BaseModel

from src.agents.base import AgentContext, try_llm
from src.models.catalog import constraints_from_prompt, load_catalog, prefilter
from src.schemas.task_spec import Constraints, TaskSpec

AGENT = "requirements"
DOC_CLIP_CHARS = 6000   # per document
DOCS_CLIP_TOTAL = 18000  # all documents together

METRICS = {"macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"}
ID_RE = re.compile(r"(^id$|_id$|^row_?id$|^index$|^uuid$)", re.I)

SYSTEM = (
    "You turn a business use-case description and its project documents into a machine-learning task "
    "specification. Pick the target column and the row identifier column only from the given column names. "
    "Set a constraint flag only if the use case or documents state it as a hard requirement. "
    "If something is unclear, list it in open_questions instead of guessing."
)


class _LLMSpec(BaseModel):
    task_type: str
    target: str
    id_column: str | None = None
    group_column: str | None = None
    primary_metric: str = "macro_f1"
    success_criterion: str | None = None
    explainable_required: bool = False
    proba_required: bool = False
    fast_inference: bool = False
    requested_models: list[str] = []
    open_questions: list[str] = []


def clip_docs(docs: dict[str, str]) -> dict[str, str]:
    """Clip each document and the total, so the prompt stays small (token budget)."""
    out: dict[str, str] = {}
    left = DOCS_CLIP_TOTAL
    for name, text in docs.items():
        if left <= 0:
            break
        n = min(DOC_CLIP_CHARS, left)
        out[name] = text if len(text) <= n else f"{text[:n]}… [clipped, {len(text) - n} chars more]"
        left -= len(out[name])
    return out


def read_docs(paths: list[Path]) -> dict[str, str]:
    """Read project documents; a directory expands to its *.md and *.txt files."""
    files: list[Path] = []
    for p in paths:
        files += sorted([*p.glob("*.md"), *p.glob("*.txt")]) if p.is_dir() else [p] if p.exists() else []
    return {f.name: f.read_text(encoding="utf-8", errors="replace") for f in files}


def _rules(prompt: str, columns: list[str], nunique: dict[str, int], n_rows: int,
           why: list[str] | None = None, alts: list[tuple[str, str]] | None = None) -> TaskSpec:
    why = why if why is not None else []
    alts = alts if alts is not None else []
    id_col = next((c for c in columns if ID_RE.search(c) and nunique.get(c, 0) == n_rows), None)
    why.append(f"ID column: '{id_col}' (name looks like an id and all {n_rows:,} values are unique)"
               if id_col else "ID column: none found (no id-like name with all-unique values)")
    mentioned = [c for c in columns if c != id_col and re.search(rf"\b{re.escape(c)}\b", prompt, re.I)]
    target = mentioned[0] if mentioned else next(c for c in reversed(columns) if c != id_col)
    if mentioned:
        why.append(f"Target: '{target}' is the first column named in the use-case text")
        alts += [(c, "also mentioned in the text, but later") for c in mentioned[1:]]
    else:
        why.append(f"Target: no column named in the text, so fell back to the last column '{target}'")
    n = nunique.get(target, 0)
    limit = max(50, n_rows // 1000)
    task_type = "classification" if n <= limit else "regression"
    why.append(f"Task type: {task_type}, because the target has {n} distinct values "
               f"({'≤' if task_type == 'classification' else '>'} {limit})")
    alts.append(("regression" if task_type == "classification" else "classification",
                 f"{n} distinct target values {'is few enough for classes' if task_type == 'classification' else 'is too many for classes'}"))
    open_q = [] if mentioned else [f"Target column guessed as '{target}' (last column). Correct?"]
    output_cols = [c for c in (id_col, target) if c]
    return TaskSpec(task_type=task_type, target=target, id_column=id_col,
                    open_questions=open_q, output={"columns": output_cols}, source="rules")


def propose_task_spec(prompt: str, columns: list[str], nunique: dict[str, int], n_rows: int,
                      ctx: AgentContext, preset: str = "quick", docs: dict[str, str] | None = None) -> TaskSpec:
    why: list[str] = []
    alts: list[tuple[str, str]] = []
    catalog = load_catalog()
    docs = clip_docs(docs or {})
    spec = _rules(prompt, columns, nunique, n_rows, why, alts)
    spec.constraints = constraints_from_prompt(prompt, catalog)
    rules_spec = spec.model_copy(deep=True)

    def ask(llm):
        doc_txt = "\n\n".join(f"### {name}\n{text}" for name, text in docs.items()) or "(none)"
        draft = spec.model_dump_json(include={"task_type", "target", "id_column", "metric", "constraints"})
        user = (f"Use case:\n{prompt}\n\nProject documents (clipped):\n{doc_txt}\n\n"
                f"Columns (names only):\n{', '.join(columns)}\n\nModels in the catalog: "
                f"{', '.join(e.name for e in catalog)}\n\nRule-based draft:\n{draft}")
        return llm.chat_json(SYSTEM, user, _LLMSpec, ctx.meter)

    if (llm_spec := try_llm(AGENT, ctx, ask)) is not None and llm_spec.target in columns:
        spec = spec.model_copy(update={
            "task_type": llm_spec.task_type if llm_spec.task_type in ("classification", "regression") else spec.task_type,
            "target": llm_spec.target,
            "id_column": llm_spec.id_column if llm_spec.id_column in columns else spec.id_column,
            "group_column": llm_spec.group_column if llm_spec.group_column in columns else None,
            "open_questions": llm_spec.open_questions,
            "source": "llm",
        })
        if llm_spec.primary_metric in METRICS:
            spec.metric.primary = llm_spec.primary_metric
        if llm_spec.success_criterion:
            spec.success_criterion = llm_spec.success_criterion
        names = {e.name for e in catalog}
        c = spec.constraints
        spec.constraints = Constraints(  # the LLM can add constraints from the docs, not remove rule hits
            cpu_only=c.cpu_only,
            explainable_required=c.explainable_required or llm_spec.explainable_required,
            proba_required=c.proba_required or llm_spec.proba_required,
            fast_inference=c.fast_inference or llm_spec.fast_inference,
            requested_models=sorted({*c.requested_models, *(m for m in llm_spec.requested_models if m in names)}),
        )
        spec.output.columns = [c for c in (spec.id_column, spec.target) if c]
    spec.budget.preset = preset  # type: ignore[assignment]
    spec.output.proba = spec.constraints.proba_required
    spec.candidate_models, spec.excluded_models = prefilter(catalog, spec.constraints)
    if spec.source == "llm":
        changed = [f"{k}: {getattr(rules_spec, k)!r} → {getattr(spec, k)!r}"
                   for k in ("task_type", "target", "id_column", "group_column") if getattr(rules_spec, k) != getattr(spec, k)]
        if rules_spec.metric.primary != spec.metric.primary:
            changed.append(f"metric: {rules_spec.metric.primary!r} → {spec.metric.primary!r}")
        why.append("LLM reviewed the rule-based draft" + (f" and changed {'; '.join(changed)}" if changed else " and kept it"))
    why.append(f"Read {len(docs)} project document(s): {', '.join(docs)}" if docs else "No project documents given")
    ctx.decide(AGENT, "Derive task spec from the use case",
               f"{spec.task_type} on '{spec.target}', primary metric {spec.metric.primary}",
               rationale=why, inputs={"prompt": prompt, "n_columns": len(columns), "n_rows": n_rows,
                                      "documents": list(docs)},
               alternatives=alts)
    c = spec.constraints
    stated = [label for flag, label in [(c.explainable_required, "explainable"), (c.proba_required, "probabilities"),
                                        (c.fast_inference, "fast inference")] if flag]
    if c.requested_models:
        stated.append(f"only {', '.join(c.requested_models)}")
    ctx.decide(AGENT, "Prefilter models by hard constraints",
               f"{len(spec.candidate_models)} candidate(s): {', '.join(m.name for m in spec.candidate_models)}",
               rationale=[f"hard constraints: CPU only{', ' + ', '.join(stated) if stated else ''}",
                          "only stated constraints remove models; Phase 4 screening decides the rest on the data"]
               + [f"{m.name}: {m.reason}" for m in spec.candidate_models],
               inputs={"constraints": c.model_dump()},
               alternatives=[(m.name, m.reason) for m in spec.excluded_models], source="rules")
    return spec
