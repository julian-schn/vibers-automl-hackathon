"""Deterministic dataset profiler (Phase 2, docs/pipeline.md). Computes stats; makes no LLM calls.

Steps: 0 scope · 1 describe (types, roles) · 2 target · 3 ballast (marked, never removed here)
· 4 signal (mutual information) · 5 quality (missing patterns, leakage, train/test overlap) · 6 CV strategy.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.pipeline.dates import date_format
from src.schemas.profile import (ColumnProfile, CVStrategy, DropCandidate, Duplicates, Profile, Quality, Scope,
                                 TargetProfile, TrainTestOverlap)

GROUP_NAME_RE = re.compile(r"(group|wave|batch|session|cluster|episode)", re.I)
NEAR_CONSTANT = 0.999
ID_UNIQUE_RATIO = 0.99   # Beschluss #10: only (almost) unique columns are IDs
ID_MIN_ROWS = 50         # below this, uniqueness says nothing
NEW_GROUP_SHARE = 0.2    # test rows with an unseen group value above this -> grouped main split
MIN_GROUPS = 10          # a key needs enough distinct values to spread over the folds
RARE_CLASS_ROWS = 30     # classes this small are never sampled down


def infer_type(s: pd.Series) -> str:
    non_null = s.dropna()
    if non_null.empty:
        return "categorical"
    if pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and set(non_null.unique()) <= {0, 1}):
        return "binary"
    # IDs: integer or text, almost every row distinct. Floats are measurements, never IDs.
    unique_ratio = non_null.nunique() / len(s)
    if len(s) >= ID_MIN_ROWS and unique_ratio >= ID_UNIQUE_RATIO and pd.api.types.is_integer_dtype(s):
        return "id"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if date_format(non_null) is not None:
        return "date"
    if len(s) >= ID_MIN_ROWS and unique_ratio >= ID_UNIQUE_RATIO:
        return "id"
    return "categorical"


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if infer_type(df[c]) == "date"]


def _duplicate_groups(df: pd.DataFrame) -> list[list[str]]:
    hashes: dict[int, list[str]] = {}
    for c in df.columns:
        h = int(pd.util.hash_pandas_object(df[c].astype(str), index=False).sum())
        hashes.setdefault(h, []).append(c)
    return [cols for cols in hashes.values() if len(cols) > 1]


def _mutual_info(X: pd.DataFrame, y: pd.Series, seed: int) -> dict[str, float]:
    enc = pd.DataFrame(index=X.index)
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s):
            enc[c] = s.fillna(s.median() if s.notna().any() else 0)
        else:
            enc[c] = s.astype("category").cat.codes
    discrete = [not pd.api.types.is_float_dtype(X[c]) for c in X.columns]
    mi = mutual_info_classif(enc, y, discrete_features=discrete, random_state=seed)
    return {c: round(float(v), 4) for c, v in zip(X.columns, mi)}


def stratified_sample(df: pd.DataFrame, target: str, n: int | None, seed: int) -> pd.DataFrame:
    """Sample ~n rows per class proportion; classes under RARE_CLASS_ROWS stay whole."""
    if not n or len(df) <= n:
        return df
    frac = n / len(df)
    parts = [g.sample(n=min(len(g), max(math.ceil(len(g) * frac), RARE_CLASS_ROWS)), random_state=seed)
             for _, g in df.groupby(target)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def plan_scope(rows_total: int, df: pd.DataFrame, max_rows: int | None, max_memory_mb: float | None) -> Scope:
    """Step 0: full data if it fits the row and memory budget, else a stratified sample."""
    memory = round(float(df.memory_usage(deep=True).sum()) / 1e6, 1)
    limits = []
    if max_rows and len(df) > max_rows:
        limits.append((max_rows, f"{len(df):,} labelled rows exceed the {max_rows:,}-row budget"))
    if max_memory_mb and memory > max_memory_mb:
        limits.append((int(len(df) * max_memory_mb / memory),
                       f"{memory:,.0f} MB in memory exceed the {max_memory_mb:,.0f} MB budget"))
    base = dict(rows_total=rows_total, rows_labelled=len(df), memory_mb=memory,
                max_rows=max_rows, max_memory_mb=max_memory_mb)
    if not limits:
        return Scope(**base, rows_used=len(df), reason="data fits the budget: train on all labelled rows")
    rows, why = min(limits)
    return Scope(**base, rows_used=rows, sampled=True,
                 reason=f"{why}: stratified sample, classes under {RARE_CLASS_ROWS} rows kept whole")


def _row_hashes(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df.astype(str), index=False)


def find_duplicates(df: pd.DataFrame, features: list[str], target: str) -> Duplicates:
    """Step 3: exact duplicate rows over the features. Marked only (Beschluss #13: never merged)."""
    h = _row_hashes(df[features])
    dup = h.duplicated(keep=False)
    if not dup.any():
        return Duplicates()
    labels = df.loc[dup, target].astype(str).groupby(h[dup]).nunique()
    return Duplicates(exact_rows=int(h.duplicated().sum()), groups=int(len(labels)),
                      conflicting_label_groups=int((labels > 1).sum()))


def missing_patterns(df: pd.DataFrame, features: list[str]) -> list[list[str]]:
    """Step 5: columns whose missing values always fall in the same rows (one cause, not many)."""
    masks: dict[int, list[str]] = {}
    for c in features:
        m = df[c].isna()
        if 0 < m.sum() < len(df):
            masks.setdefault(int(pd.util.hash_pandas_object(m, index=False).sum()), []).append(c)
    return [cols for cols in masks.values() if len(cols) > 1]


def train_test_overlap(train: pd.DataFrame, test: pd.DataFrame, types: dict[str, str]) -> TrainTestOverlap:
    """Step 5: how much of the test set is new to the model (unseen categories, unseen rows)."""
    unseen = {}
    for c, t in types.items():
        if t == "categorical" and c in test.columns:
            vals = test[c].dropna()
            share = float((~vals.isin(set(train[c].dropna()))).sum() / len(test)) if len(test) else 0.0
            if share > 0:
                unseen[c] = round(share, 4)
    shared = [c for c in types if c in test.columns and types[c] != "id"]
    in_train = _row_hashes(test[shared]).isin(set(_row_hashes(train[shared]))).mean() if shared else 0.0
    return TrainTestOverlap(test_rows=len(test), unseen_share=unseen, rows_in_train=round(float(in_train), 4))


def pick_cv_strategy(df: pd.DataFrame, types: dict[str, str], group_hint: str | None,
                     overlap: TrainTestOverlap | None = None) -> CVStrategy:
    """Step 6 (Beschluss #1): StratifiedKFold unless the test set brings new groups.

    1. a group column set by the user in the task spec -> grouped main split
    2. a categorical key where > NEW_GROUP_SHARE of test rows carry an unseen value -> grouped main split,
       because validation must face new groups the way the test set does
    3. otherwise stratified; a key that looks like a grouping key (by name) is re-scored grouped as a
       robustness check. Grouped folds hide classes that sit in one group and are too pessimistic when
       test groups also occur in train (both true for the retail dataset).
    """
    if group_hint and group_hint in df.columns:
        return CVStrategy(kind="stratified_group", group_column=group_hint,
                          reason=f"group column '{group_hint}' set in the task spec")

    def repeats(c: str) -> bool:
        return MIN_GROUPS <= df[c].nunique() < len(df) / 5

    unseen = (overlap.unseen_share if overlap else {})
    new_groups = {c: v for c, v in unseen.items() if v > NEW_GROUP_SHARE and types.get(c) == "categorical" and repeats(c)}
    if new_groups:
        c = max(new_groups, key=new_groups.get)
        return CVStrategy(kind="stratified_group", group_column=c,
                          reason=f"{new_groups[c]:.0%} of test rows have a '{c}' value never seen in train: "
                                 "validation folds must contain unseen groups too")
    named = [c for c, t in types.items() if t == "categorical" and GROUP_NAME_RE.search(c) and repeats(c)]
    if named:
        c = named[0]
        why = (f"test rows reuse known '{c}' values ({unseen.get(c, 0):.0%} unseen)" if overlap
               else "no test set to check for new groups")
        return CVStrategy(kind="stratified", robustness_group_column=c,
                          reason=f"stratified main split, {why}; '{c}' looks like a grouping key, so grouped "
                                 "folds on it are reported as a robustness check")
    return CVStrategy(kind="stratified", reason="no grouping key detected" +
                      ("" if overlap else "; no test set to check for new groups"))


def build_profile(
    df: pd.DataFrame,
    target: str,
    id_column: str | None = None,
    group_column: str | None = None,
    seed: int = 42,
    mi_sample: int = 20_000,
    test: pd.DataFrame | None = None,
    max_rows: int | None = None,
    max_memory_mb: float | None = None,
) -> Profile:
    rows_total = len(df)
    missing_target = int(df[target].isna().sum())
    df = df[df[target].notna()]  # unlabeled rows cannot be learned from
    scope = plan_scope(rows_total, df, max_rows, max_memory_mb)
    y = df[target].astype(str)
    features = [c for c in df.columns if c not in {target, id_column}]
    types = {c: infer_type(df[c]) for c in features}

    # step 3: mark ballast. Nothing is removed here; Phase 3 decides.
    top_ratio = {c: df[c].value_counts(normalize=True, dropna=False).iloc[0] for c in features}
    near_constant = [c for c in features if top_ratio[c] >= NEAR_CONSTANT]
    dup_groups = _duplicate_groups(df[features])
    candidates = []
    for c in features:
        if c in near_constant:
            const = df[c].nunique(dropna=False) <= 1
            candidates.append(DropCandidate(column=c, reason="constant" if const else "near_constant",
                                            detail=f"top value covers {top_ratio[c]:.2%} of rows"))
        elif twin := next((g[0] for g in dup_groups if c in g[1:]), None):
            candidates.append(DropCandidate(column=c, reason="identical", detail=f"identical to '{twin}'"))
        elif types[c] == "id":
            candidates.append(DropCandidate(column=c, reason="id",
                                            detail=f"{df[c].nunique() / len(df):.1%} of rows have a distinct value"))
    drop = sorted(d.column for d in candidates)

    sample = df.sample(n=min(mi_sample, len(df)), random_state=seed)
    mi_cols = [c for c in features if c not in drop]
    mi = _mutual_info(sample[mi_cols], sample[target].astype(str), seed)

    overlap = train_test_overlap(df, test, types) if test is not None else None
    cv = pick_cv_strategy(df, types, group_column, overlap)
    leakage = [c for c, v in mi.items() if v > 0.9 * float(np.log(y.nunique()))]

    columns = []
    for c in features:
        role = "drop" if c in drop else "group" if c == cv.group_column else ("id" if types[c] == "id" else "feature")
        vc = df[c].value_counts(normalize=True, dropna=False)
        columns.append(ColumnProfile(
            name=c, type=types[c], role=role,
            missing_ratio=round(float(df[c].isna().mean()), 4),
            cardinality=int(df[c].nunique()),
            top_value_ratio=round(float(vc.iloc[0]), 4),
            mutual_info=mi.get(c),
        ))

    counts = y.value_counts()
    dist = (counts / counts.sum()).round(4).to_dict()
    imbalance = float(counts.max() / counts.min())
    target_profile = TargetProfile(
        name=target, n_classes=int(y.nunique()), distribution=dist,
        imbalance_ratio=round(imbalance, 2),
        metric_reco="macro_f1" if imbalance > 3 else "accuracy",
    )

    hypotheses = []
    if (dates := [c for c, t in types.items() if t == "date" and c not in drop]):
        hypotheses.append(f"intervals between date columns ({len(dates)}) may carry signal")
    if (miss := [c.name for c in columns if 0.05 < c.missing_ratio < 1 and c.role == "feature"]):
        hypotheses.append(f"missingness may be informative: {', '.join(miss[:5])}")

    return Profile(
        n_rows=len(df), n_cols=df.shape[1], scope=scope, columns=columns, target=target_profile,
        quality=Quality(near_constant=near_constant, duplicate_columns=dup_groups, leakage_suspects=leakage,
                        missing_patterns=missing_patterns(df, features), test_overlap=overlap,
                        missing_target=missing_target),
        cv_strategy=cv, drop=drop, drop_candidates=candidates, duplicates=find_duplicates(df, features, target),
        signal_ranking=sorted(mi, key=mi.get, reverse=True),
        hypotheses=hypotheses,
    )
