"""Phase 1 agent: natural-language use case + column names -> TaskSpec.

The LLM sees only the prompt and column names, never data values.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.agents.base import AgentContext, try_llm
from src.schemas.task_spec import TaskSpec

ID_RE = re.compile(r"(^id$|_id$|^row_?id$|^index$|^uuid$)", re.I)

SYSTEM = (
    "You turn a business use-case description into a machine-learning task specification. "
    "Pick the target column and the row identifier column only from the given column names. "
    "If something is unclear, list it in open_questions instead of guessing."
)


class _LLMSpec(BaseModel):
    task_type: str
    target: str
    id_column: str | None = None
    group_column: str | None = None
    primary_metric: str = "macro_f1"
    open_questions: list[str] = []


def _rules(prompt: str, columns: list[str], nunique: dict[str, int], n_rows: int) -> TaskSpec:
    id_col = next((c for c in columns if ID_RE.search(c) and nunique.get(c, 0) == n_rows), None)
    mentioned = [c for c in columns if c != id_col and re.search(rf"\b{re.escape(c)}\b", prompt, re.I)]
    target = mentioned[0] if mentioned else next(c for c in reversed(columns) if c != id_col)
    n = nunique.get(target, 0)
    task_type = "classification" if n <= max(50, n_rows // 1000) else "regression"
    open_q = [] if mentioned else [f"Target column guessed as '{target}' (last column). Correct?"]
    output_cols = [c for c in (id_col, target) if c]
    return TaskSpec(task_type=task_type, target=target, id_column=id_col,
                    open_questions=open_q, output={"columns": output_cols}, source="rules")


def propose_task_spec(prompt: str, columns: list[str], nunique: dict[str, int], n_rows: int,
                      ctx: AgentContext, preset: str = "quick") -> TaskSpec:
    spec = _rules(prompt, columns, nunique, n_rows)

    def ask(llm):
        user = f"Use case:\n{prompt}\n\nColumns:\n{', '.join(columns)}\n\nRule-based draft:\n{spec.model_dump_json()}"
        return llm.chat_json(SYSTEM, user, _LLMSpec, ctx.meter)

    if (llm_spec := try_llm("business", ctx, ask)) is not None and llm_spec.target in columns:
        spec = spec.model_copy(update={
            "task_type": llm_spec.task_type if llm_spec.task_type in ("classification", "regression") else spec.task_type,
            "target": llm_spec.target,
            "id_column": llm_spec.id_column if llm_spec.id_column in columns else spec.id_column,
            "group_column": llm_spec.group_column if llm_spec.group_column in columns else None,
            "open_questions": llm_spec.open_questions,
            "source": "llm",
        })
        spec.output.columns = [c for c in (spec.id_column, spec.target) if c]
    spec.budget.preset = preset  # type: ignore[assignment]
    return spec
