"""CSV contracts and repeatable validation splits."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)


def csv_columns(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    if not columns or any(not column.strip() for column in columns):
        raise ValueError(f"{path.name}: expected a header with named columns.")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{path.name}: column names must be unique.")
    return columns


def read_csv(path: Path, text_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    columns = csv_columns(path)
    text_types = {column: "string" for column in text_columns if column in columns}
    frame = pd.read_csv(
        path, dtype=text_types, encoding="utf-8-sig", keep_default_na=False,
        na_values=[""], low_memory=False,
    )
    if frame.empty:
        raise ValueError(f"{path.name}: the CSV contains no data rows.")
    # With a malformed row, pandas can otherwise implicitly consume a column as the index.
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"{path.name}: a data row has more fields than the header.")
    return frame


def validate_id(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        raise ValueError(f"Missing ID column: {column}.")
    ids = frame[column].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"ID column {column} contains empty values.")
    if ids.duplicated().any():
        raise ValueError(f"ID column {column} contains duplicate values.")
    return ids


def training_inputs(
    frame: pd.DataFrame, target: str, id_column: str | None, group_column: str | None
) -> tuple[pd.DataFrame, pd.Series]:
    if target not in frame:
        raise ValueError(f"Missing target column: {target}.")
    if target in (id_column, group_column):
        raise ValueError("The target, ID, and validation group must use separate columns.")
    if id_column:
        validate_id(frame, id_column)
    labels = frame[target].astype("string")
    if labels.isna().any() or labels.str.strip().eq("").any():
        raise ValueError(f"Target column {target} contains empty labels.")
    if labels.nunique() < 2:
        raise ValueError("Training requires at least two classes.")
    features = frame.drop(columns=[column for column in (target, id_column) if column])
    if not len(features.columns):
        raise ValueError("Training requires at least one feature column.")
    return features, labels.astype(str)


def date_columns(frame: pd.DataFrame) -> list[str]:
    dates = []
    for column in frame.select_dtypes(exclude=[np.number, "bool"]).columns:
        sample = frame[column].dropna().head(512).astype(str)
        if not sample.empty and sample.str.fullmatch(r"\d{4}-\d{2}-\d{2}").mean() >= 0.98:
            parsed = pd.to_datetime(sample, format="%Y-%m-%d", errors="coerce")
            if parsed.notna().mean() >= 0.98:
                dates.append(column)
    return dates


def fingerprints(features: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(features, index=False)


def profile(
    features: pd.DataFrame, labels: pd.Series, *,
    groups: pd.Series | None = None, group_column: str | None = None, time_column: str | None = None,
) -> dict:
    dates = set(date_columns(features))
    columns = []
    fingerprints_by_column = {}
    redundant = []
    for name in features:
        values = features[name]
        kind = "categorical"
        if name in dates:
            kind = "date"
        elif pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            kind = "numeric"
        role = "group" if name == group_column else "time" if name == time_column else "feature"
        frequencies = values.value_counts(dropna=False)
        dominant_share = float(frequencies.iloc[0] / len(values))
        columns.append({
            "column": name, "kind": kind, "role": role, "missing": int(values.isna().sum()),
            "distinct": int(values.nunique()), "constant": bool(len(frequencies) <= 1),
            "dominant_share": round(dominant_share, 6),
        })
        # A hash narrows the comparison; equality verifies the actual column values.
        fingerprint = blake2b(pd.util.hash_pandas_object(values, index=False).to_numpy(), digest_size=16).digest()
        same_column = fingerprints_by_column.get(fingerprint)
        if same_column is not None and values.equals(features[same_column]):
            redundant.append([same_column, name])
        else:
            fingerprints_by_column[fingerprint] = name
    row_keys = fingerprints(features)
    class_counts = {label: int(count) for label, count in labels.value_counts().items()}
    class_groups = {}
    if groups is not None:
        class_groups = {
            label: int(count) for label, count in
            pd.DataFrame({"label": labels, "group": groups}).groupby("label")["group"].nunique().items()
        }
    return {
        "rows": len(features),
        "feature_count": len(columns),
        "features": columns,
        "class_counts": class_counts,
        "largest_class_share": max(class_counts.values()) / len(labels),
        "class_groups": class_groups,
        "duplicate_feature_rows": int(row_keys.duplicated().sum()),
        "conflicting_feature_groups": int(labels.groupby(row_keys).nunique().gt(1).sum()),
        "identical_feature_columns": redundant,
        "memory_mb": round(float(features.memory_usage(index=False, deep=True).sum()) / 1024**2, 2),
    }


def sample_positions(labels: pd.Series, limit: int | None, seed: int) -> np.ndarray:
    """Cap a training partition while preserving up to ten rows of every observed class."""
    if limit is None or limit >= len(labels):
        return np.arange(len(labels))
    positions = labels.groupby(labels, sort=True).indices
    counts = np.asarray([len(indices) for indices in positions.values()])
    minimum = np.minimum(counts, 10)
    if limit < minimum.sum():
        raise ValueError(f"--max-train-rows must be at least {int(minimum.sum())} to preserve class support.")
    capacities = counts - minimum
    quotas = capacities * ((limit - minimum.sum()) / capacities.sum())
    allocation = np.floor(quotas).astype(int)
    remaining = limit - int((allocation + minimum).sum())
    allocation[np.argsort(-(quotas - allocation), kind="stable")[:remaining]] += 1
    rng = np.random.default_rng(seed)
    kept = [
        rng.choice(indices, int(count), replace=False)
        for indices, count in zip(positions.values(), minimum + allocation)
    ]
    return np.sort(np.concatenate(kept))


@dataclass(frozen=True)
class Validation:
    development: np.ndarray
    holdout: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]


def build_validation(
    labels: pd.Series, groups: pd.Series | None, holdout_size: float, cv_folds: int, seed: int,
    times: pd.Series | None = None,
) -> Validation:
    """Choose splits using class support and group membership before fitting any models."""
    positions = np.arange(len(labels))
    if labels.value_counts().min() < 3:
        raise ValueError("Each class needs at least 3 rows for holdout and cross-validation.")
    classes = labels.nunique()

    def covers(indices: np.ndarray) -> bool:
        return labels.iloc[indices].nunique() == classes

    if times is not None:
        timestamps = pd.to_datetime(times.astype("string"), format="mixed", errors="coerce", utc=True)
        if timestamps.isna().any():
            raise ValueError("The time column must contain a valid timestamp on every row.")
        time_ids, unique_times = pd.factorize(timestamps, sort=True)
        if len(unique_times) < 4:
            raise ValueError("Temporal validation needs at least four distinct timestamps.")
        cut = min(len(labels) - 1, int(len(labels) * (1 - holdout_size)))
        threshold = int(np.sort(time_ids)[cut])
        development = positions[time_ids < threshold]
        holdout = positions[time_ids >= threshold]
        if covers(development) and covers(holdout):
            for count in range(min(cv_folds, threshold - 1), 1, -1):
                folds = tuple(
                    (
                        np.flatnonzero(np.isin(time_ids[development], fit_times)),
                        np.flatnonzero(np.isin(time_ids[development], val_times)),
                    )
                    for fit_times, val_times in TimeSeriesSplit(n_splits=count).split(np.arange(threshold))
                )
                if all(covers(development[part]) for fold in folds for part in fold):
                    return Validation(development, holdout, folds)
        raise ValueError("Chronological splits lack class coverage. Adjust the holdout or collect earlier labels.")

    if groups is None:
        development, holdout = train_test_split(
            positions, stratify=labels, test_size=holdout_size, random_state=seed
        )
        if not covers(holdout) or labels.iloc[development].value_counts().min() < 2:
            raise ValueError("Stratified holdout lacks class coverage. Adjust --holdout-size or add data.")
        dev_labels = labels.iloc[development]
        folds = StratifiedKFold(
            n_splits=min(cv_folds, int(dev_labels.value_counts().min())),
            shuffle=True,
            random_state=seed,
        ).split(development, dev_labels)
        return Validation(development, holdout, tuple(folds))

    if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
        raise ValueError("Validation groups contain empty values.")
    group_support = pd.DataFrame({"label": labels, "group": groups}).groupby("label")["group"].nunique()
    too_few = group_support[group_support < 3]
    if not too_few.empty:
        examples = ", ".join(too_few.index[:5])
        raise ValueError(f"Grouped validation needs 3 distinct groups per class. Too few for: {examples}.")

    candidates = []
    group_folds = min(max(2, round(1 / holdout_size)), groups.nunique(), int(labels.value_counts().min()))
    for split_seed in range(seed, seed + 3):
        splitter = StratifiedGroupKFold(n_splits=group_folds, shuffle=True, random_state=split_seed)
        candidates.extend(splitter.split(positions, labels, groups))
    shuffle = GroupShuffleSplit(n_splits=16, test_size=holdout_size, random_state=seed)
    candidates.extend(shuffle.split(positions, labels, groups))
    class_shares = labels.value_counts(normalize=True)

    def loss(split: tuple[np.ndarray, np.ndarray]) -> float:
        _, holdout = split
        shares = labels.iloc[holdout].value_counts(normalize=True)
        return abs(len(holdout) / len(labels) - holdout_size) + float((shares - class_shares).abs().sum())

    for development, holdout in sorted(
        (split for split in candidates if all(covers(indices) for indices in split)), key=loss
    ):
        dev_labels, dev_groups = labels.iloc[development], groups.iloc[development]
        dev_support = pd.DataFrame({"label": dev_labels, "group": dev_groups}).groupby("label")["group"].nunique()
        for count in range(min(cv_folds, int(dev_support.min())), 1, -1):
            for split_seed in range(seed, seed + 3):
                splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=split_seed)
                folds = tuple(splitter.split(development, dev_labels, dev_groups))
                if all(covers(development[part]) for fold in folds for part in fold):
                    return Validation(development, holdout, folds)
    raise ValueError("Could not build grouped splits with all classes. Change the group column or holdout size.")
