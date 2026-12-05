"""Fixed leakage checks shared by gate G3 and the tests (docs/pipeline.md Phase 3 step 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.transforms import TabularFeatures


def leakage_checks(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, features: dict[str, Any]) -> dict[str, bool]:
    """Structural checks on the prepared data. All must be True for G3.

    Fits the feature transform on the training part of the first fold only and transforms its
    validation part, the way every CV fold does.
    """
    folds = np.asarray(folds)
    checks = {
        "target_not_in_features": y.name not in X.columns,
        "every_row_in_a_fold": len(folds) == len(X) and bool((folds >= 0).all()),
    }
    if not checks["every_row_in_a_fold"]:
        return checks
    val = folds == folds.min()
    tr = ~val
    t = TabularFeatures(**features).fit(X[tr])
    out = t.transform(X[val])
    checks["categories_from_train_fold_only"] = all(
        set(t.categories_[c]) <= set(X.loc[tr, c].dropna().astype(str)) for c in t.cat_cols_)
    target = y[val].astype(str).to_numpy()
    checks["no_feature_equals_target"] = not any(
        (out[c].astype(str).to_numpy() == target).all() for c in out.columns)
    checks["output_columns_stable"] = list(out.columns) == list(t.feature_names_out_)
    return checks
