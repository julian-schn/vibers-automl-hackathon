"""LLM feature hypotheses as a JSON spec (Phase 3 step 3b, docs/pipeline.md).

The Feature agent never writes code. It returns ops from a fixed menu; ``validate_ops`` checks
them against the profile (columns exist, types fit) and ``apply_ops`` executes them with tested
code inside ``TabularFeatures``. Unknown ops or columns are rejected, never executed.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.pipeline.dates import parse_dates

MAX_OPS = 5

OpName = Literal["date_diff", "eq_flag", "ratio", "is_value"]


class FeatureOp(BaseModel):
    op: OpName = Field(description="date_diff(a,b)=b-a in days · eq_flag(a,b)=a==b · ratio(a,b)=a/b · "
                                   "is_value(a,value)=a==value")
    a: str = Field(description="column name")
    b: str | None = Field(None, description="second column (not for is_value)")
    value: str | None = Field(None, description="only for is_value")
    reason: str = Field("", description="one sentence: why this could predict the target")

    @property
    def name(self) -> str:
        return f"llm__{self.op}__{self.a}__{self.b if self.b is not None else self.value}"


class FeatureSpec(BaseModel):
    features: list[FeatureOp] = Field(default_factory=list, description=f"at most {MAX_OPS} proposals")


def validate_ops(ops: list[FeatureOp], types: dict[str, str]) -> tuple[list[FeatureOp], list[tuple[FeatureOp, str]]]:
    """Split proposals into executable ops and rejected ones (with the reason).

    ``types``: column -> profile type (numeric, binary, categorical, date, id) of usable columns.
    """
    ok, rejected, seen = [], [], set()
    for op in ops[:MAX_OPS]:
        cols = [op.a] + ([op.b] if op.op != "is_value" else [])
        missing = [c for c in cols if c is None or c not in types]
        if missing:
            rejected.append((op, f"unknown or unusable column(s): {', '.join(str(c) for c in missing)}"))
        elif op.op == "date_diff" and not all(types[c] == "date" for c in cols):
            rejected.append((op, "date_diff needs two date columns"))
        elif op.op == "ratio" and not all(types[c] in ("numeric", "binary") for c in cols):
            rejected.append((op, "ratio needs two numeric columns"))
        elif op.op in ("date_diff", "eq_flag", "ratio") and op.a == op.b:
            rejected.append((op, "needs two different columns"))
        elif op.op == "is_value" and op.value is None:
            rejected.append((op, "is_value needs a value"))
        elif op.name in seen:
            rejected.append((op, "duplicate proposal"))
        else:
            seen.add(op.name)
            ok.append(op)
    for op in ops[MAX_OPS:]:
        rejected.append((op, f"more than {MAX_OPS} proposals"))
    return ok, rejected


def apply_ops(X: pd.DataFrame, ops: list[dict], date_formats: dict[str, str | None]) -> dict[str, pd.Series]:
    """Execute validated ops (as dicts, so they survive sklearn cloning and JSON). Missing input -> NaN."""
    out: dict[str, pd.Series] = {}
    nan = pd.Series(np.nan, index=X.index)
    for d in ops:
        op = FeatureOp.model_validate(d)
        a = X[op.a] if op.a in X else nan
        b = X[op.b] if op.b is not None and op.b in X else nan
        if op.op == "date_diff":
            da, db = (parse_dates(s, date_formats.get(c)) for s, c in ((a, op.a), (b, op.b)))
            out[op.name] = (db - da).dt.days.astype("float32")
        elif op.op == "ratio":
            num, den = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
            out[op.name] = (num / den.where(den != 0)).astype("float32")
        elif op.op == "eq_flag":
            out[op.name] = (a.astype("string") == b.astype("string")).fillna(False).astype("int8")
        else:  # is_value
            out[op.name] = (a.astype("string") == str(op.value)).fillna(False).astype("int8")
    return out
