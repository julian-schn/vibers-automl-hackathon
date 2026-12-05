"""Generic feature generators (Phase 3 step 3, docs/pipeline.md Beschluss #9).

Each generator works on any table and only fires when matching columns exist. None of them
reads the target. Anything learned from data (which pairs to compare, value frequencies) is
learned by ``TabularFeatures.fit`` inside the CV fold; the functions here are the pure parts.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

FAR_FUTURE_YEAR = 2090    # e.g. 2099-12-31 = evergreen / open-ended, not a real timestamp
EQ_MIN_JACCARD = 0.5      # two columns "share a vocabulary" if half their distinct values overlap
EQ_MAX_PAIRS = 20         # cap the quadratic blow-up on wide tables
FREQ_MIN_LEVELS = 3       # frequency of a 2-level column says nothing the column doesn't

# feature name suffix -> generator, for feature_set.json (issue #13)
ORIGINS = {"__minus__": "date_diff", "__far_future": "special_value", "__missing": "missing_flag",
           "__eq__": "eq_flag", "__freq": "frequency"}


def origin(feature: str) -> str:
    if feature.startswith("llm__"):
        return "llm"
    return next((g for sfx, g in ORIGINS.items() if sfx in feature), "raw")


def date_diffs(days: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Every pairwise difference in days. Needs at least two date columns."""
    return {f"{b}__minus__{a}": days[b] - days[a] for a, b in combinations(days, 2)}


def far_future_flags(parsed: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Special-value flag for dates far in the future (placeholders like 2099-12-31)."""
    return {f"{c}__far_future": (d.dt.year >= FAR_FUTURE_YEAR).astype("int8") for c, d in parsed.items()}


def missing_flags(X: pd.DataFrame, cols: list[str]) -> dict[str, pd.Series]:
    """One indicator per column that had gaps at fit time (missingness is signal here)."""
    return {f"{c}__missing": (X[c].isna() if c in X else pd.Series(True, index=X.index)).astype("int8")
            for c in cols}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def find_equality_pairs(X: pd.DataFrame, cols: list[str]) -> list[tuple[str, str]]:
    """Column pairs with a shared vocabulary whose equality actually varies.

    Identical columns (always equal) and unrelated ones (never equal) give a constant flag and
    are skipped. Compared as strings so 12 and "12" match.
    """
    as_str = {c: X[c].astype("string") for c in cols}
    vocab = {c: set(s.dropna().unique()) for c, s in as_str.items()}
    pairs = []
    for a, b in combinations(cols, 2):
        if _jaccard(vocab[a], vocab[b]) < EQ_MIN_JACCARD:
            continue
        eq = (as_str[a] == as_str[b]).fillna(False)
        if 0 < eq.mean() < 1:
            pairs.append((a, b))
        if len(pairs) >= EQ_MAX_PAIRS:
            break
    return pairs


def equality_flags(X: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict[str, pd.Series]:
    out = {}
    for a, b in pairs:
        if a in X and b in X:
            eq = (X[a].astype("string") == X[b].astype("string")).fillna(False)
        else:
            eq = pd.Series(False, index=X.index)
        out[f"{a}__eq__{b}"] = eq.astype("int8")
    return out


def fit_frequencies(X: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    """Share of rows per level, learned in the fold. Only for columns with enough levels."""
    freqs = {}
    for c in cols:
        vc = X[c].astype("string").value_counts(normalize=True, dropna=True)
        if len(vc) >= FREQ_MIN_LEVELS:
            freqs[c] = {str(k): float(v) for k, v in vc.items()}
    return freqs


def frequency_encoding(X: pd.DataFrame, freqs: dict[str, dict[str, float]]) -> dict[str, pd.Series]:
    """Unseen or missing levels get 0: the model sees them as 'never observed in training'."""
    out = {}
    for c, table in freqs.items():
        s = X[c].astype("string") if c in X else pd.Series(pd.NA, index=X.index, dtype="string")
        out[f"{c}__freq"] = s.map(table).astype("float32").fillna(np.float32(0))
    return out
