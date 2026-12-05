"""Date detection and parsing for common formats (not only ISO).

The format is detected once (on training data) and reused, so train and test parse alike.
"""

from __future__ import annotations

import re

import pandas as pd

_PATTERNS: list[tuple[re.Pattern, str | None]] = [
    (re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?"), "ISO8601"),
    (re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}$"), "%d.%m.%Y"),       # 05.12.2026 (German)
    (re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$"), "%Y/%m/%d"),
    (re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"), None),               # ambiguous d/m vs m/d
]


def date_format(s: pd.Series, threshold: float = 0.95) -> str | None:
    """Return a pandas format string if ``s`` looks like dates, else None."""
    if pd.api.types.is_numeric_dtype(s):
        return None
    sample = s.dropna().astype(str).str.strip().head(500)
    if sample.empty:
        return None
    for pattern, fmt in _PATTERNS:
        if sample.str.match(pattern).mean() >= threshold:
            if fmt is not None:
                return fmt
            first = sample.str.split("/").str[0].astype(int)
            return "%d/%m/%Y" if (first > 12).any() else "%m/%d/%Y"
    return None


def parse_dates(s: pd.Series, fmt: str | None = None) -> pd.Series:
    fmt = fmt or date_format(s)
    if fmt is None:
        return pd.to_datetime(s, errors="coerce")
    return pd.to_datetime(s.astype("string").str.strip(), errors="coerce", format=fmt)
