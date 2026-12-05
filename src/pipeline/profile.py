"""Deterministic dataset profiler (Phase 2). Computes stats; makes no LLM calls."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.pipeline.dates import date_format
from src.schemas.profile import ColumnProfile, CVStrategy, Profile, Quality, TargetProfile

GROUP_NAME_RE = re.compile(r"(group|wave|batch|session|cluster|episode)", re.I)
NEAR_CONSTANT = 0.999


def infer_type(s: pd.Series) -> str:
    non_null = s.dropna()
    if non_null.empty:
        return "categorical"
    if pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and set(non_null.unique()) <= {0, 1}):
        return "binary"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if date_format(non_null) is not None:
        return "date"
    if non_null.nunique() == len(non_null) and len(non_null) > 50:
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


def pick_cv_strategy(df: pd.DataFrame, types: dict[str, str], group_hint: str | None) -> CVStrategy:
    # TODO(team): decide grouped vs stratified CV before tuning further.
    # Grouping on assortment_wave_id (AGENTS.md default) scores LightGBM ~0.54 Macro-F1 (quick preset),
    # plain stratified ~0.84. Every test wave also appears in train, so grouped CV may be too
    # pessimistic for this test set; CONTACT_01/04 occur in only one wave. Open question on the
    # whiteboard (docs/scaffold.excalidraw, Evaluation phase). The decision changes every CV
    # score and the G4 baseline comparison, so make it once and log it in reports/experiments.md.
    if group_hint and group_hint in df.columns:
        return CVStrategy(kind="stratified_group", group_column=group_hint, reason="group column given in task_spec")
    for c, t in types.items():
        if t == "categorical" and GROUP_NAME_RE.search(c) and 1 < df[c].nunique() < len(df) / 5:
            return CVStrategy(
                kind="stratified_group", group_column=c,
                reason=f"'{c}' looks like a grouping key with repeated values; keep groups in one fold",
            )
    return CVStrategy(kind="stratified", reason="no grouping key detected")


def build_profile(
    df: pd.DataFrame,
    target: str,
    id_column: str | None = None,
    group_column: str | None = None,
    seed: int = 42,
    mi_sample: int = 20_000,
) -> Profile:
    missing_target = int(df[target].isna().sum())
    df = df[df[target].notna()]  # unlabeled rows cannot be learned from
    y = df[target].astype(str)
    features = [c for c in df.columns if c not in {target, id_column}]
    types = {c: infer_type(df[c]) for c in features}

    near_constant = [
        c for c in features
        if df[c].value_counts(normalize=True, dropna=False).iloc[0] >= NEAR_CONSTANT
    ]
    dup_groups = _duplicate_groups(df[features])
    drop = sorted(set(near_constant) | {c for g in dup_groups for c in g[1:]}
                  | {c for c, t in types.items() if t == "id"})

    sample = df.sample(n=min(mi_sample, len(df)), random_state=seed)
    mi_cols = [c for c in features if c not in drop]
    mi = _mutual_info(sample[mi_cols], sample[target].astype(str), seed)

    cv = pick_cv_strategy(df, types, group_column)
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
        n_rows=len(df), n_cols=df.shape[1], columns=columns, target=target_profile,
        quality=Quality(near_constant=near_constant, duplicate_columns=dup_groups, leakage_suspects=leakage,
                        missing_target=missing_target),
        cv_strategy=cv, drop=drop,
        signal_ranking=sorted(mi, key=mi.get, reverse=True),
        hypotheses=hypotheses,
    )
