"""Phase 6 step 3: check new data against the run's generated ``schema.py`` before predicting.

``check_input(df, schema_path)`` returns an ``InputCheck`` with two lists of plain-language
messages, so callers can tell blocking problems from drift:

- ``errors`` block prediction: a missing column, a value of the wrong kind (text in a numeric
  column, a fraction in an integer column, an unparseable date) and a missing value in a column
  that never had one. These are exactly the failures the generated pandera schema raises.
- ``warnings`` do not block: a category outside the known set (the schema only warns; the model
  encodes unseen levels) and extra columns (the schema is non-strict and prediction ignores them,
  e.g. a target column left in the file).

The pandera logic stays in the generated file: this module imports it by path, runs its
``validate`` and only turns pandera's failure cases and warnings into messages.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import pandas as pd
from pandera.errors import SchemaError, SchemaErrors

from src.pipeline.schema import load_schema

MAX_EXAMPLES = 3  # offending values quoted per message
_ISIN = re.compile(r"Column '(?P<col>.+?)' failed element-wise validator .*?isin\(.*\) failure cases: (?P<cases>.*)",
                   re.S)


@dataclass
class InputCheck:
    errors: list[str] = field(default_factory=list)    # block prediction
    warnings: list[str] = field(default_factory=list)  # reported, prediction goes on

    @property
    def ok(self) -> bool:
        return not self.errors


_modules: dict[tuple[str, float], ModuleType] = {}


def _schema(path: Path) -> ModuleType:
    key = (str(path.resolve()), path.stat().st_mtime)
    if key not in _modules:
        _modules[key] = load_schema(path)
    return _modules[key]


def _examples(values) -> str:
    vals = list(dict.fromkeys(str(v) for v in values if not pd.isna(v)))
    more = ", ..." if len(vals) > MAX_EXAMPLES else ""
    return f" (e.g. {', '.join(vals[:MAX_EXAMPLES])}{more})" if vals else ""


def _errors(cases: pd.DataFrame) -> list[str]:
    out = []
    for (col, check), g in cases.groupby(["column", "check"], dropna=False, sort=False):
        check = str(check)
        if check == "column_in_dataframe":
            out += [f"missing column '{c}'" for c in g["failure_case"]]
        elif check == "not_nullable":
            out.append(f"column '{col}': {len(g)} missing value(s), but it had none in training")
        elif g["index"].isna().all():  # column-level kind check (numeric, integer, text, date)
            out.append(f"column '{col}': values are not of the expected kind ({check})")
        else:
            out.append(f"column '{col}': {len(g)} value(s) fail check '{check}'{_examples(g['failure_case'])}")
    return out


def _warning(msg: str) -> str:
    m = _ISIN.match(msg)
    if not m:
        return msg.splitlines()[0]
    cases = [c.strip() for c in m["cases"].split(",")]
    return f"column '{m['col']}': unseen category value(s){_examples(cases)}"


def check_input(df: pd.DataFrame, schema_path: Path | str) -> InputCheck:
    """Validate ``df`` with the generated schema. Never raises for bad data; returns the messages."""
    mod = _schema(Path(schema_path))
    result = InputCheck()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            mod.validate(df, lazy=True)
        except SchemaErrors as e:
            result.errors = _errors(e.failure_cases)
        except SchemaError as e:  # only if a schema validates eagerly
            result.errors = [str(e).splitlines()[0]]
    for w in caught:
        msg = _warning(str(w.message))
        if msg not in result.warnings:
            result.warnings.append(msg)
    extra = [str(c) for c in df.columns if c not in mod.SCHEMA.columns]
    if extra:
        result.warnings.append(f"extra column(s) ignored: {', '.join(extra)}")
    return result
