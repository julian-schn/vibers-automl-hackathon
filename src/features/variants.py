"""Pipeline variants per model family (Phase 3 steps 4-5, docs/pipeline.md).

- ``tree``: ``TabularFeatures`` alone. Categoricals and NaN stay native (LightGBM, CatBoost).
- ``linear``: the same generators, then imputation, encoding and scaling for models that need
  a dense, finite, comparable-scale matrix (LogisticRegression).

Both variants are plain sklearn steps, so they are fit inside the CV fold when placed in front
of the model in a ``Pipeline``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.features.transforms import TabularFeatures

VARIANTS = ("tree", "linear")
ONEHOT_MAX_LEVELS = 15     # <= 15 levels -> one-hot, more -> target encoding (keeps width bounded)
MISSING_LEVEL = "__missing__"


class LinearEncoder(BaseEstimator, TransformerMixin):
    """Impute, encode and scale the ``TabularFeatures`` output for linear models.

    Numeric: ``SimpleImputer(median, add_indicator=True)`` + ``StandardScaler``.
    Categorical with <= ``onehot_max_levels`` levels: ``OneHotEncoder(handle_unknown="ignore")``.
    Categorical with more levels: ``TargetEncoder`` (cross-fitted on the training data it sees,
    so its own fit rows are not encoded with their own target), then scaled.
    Missing and unseen categories become one ``__missing__`` level before encoding.
    The column split is decided in ``fit``, i.e. on the training fold only.
    """

    def __init__(self, onehot_max_levels: int = ONEHOT_MAX_LEVELS, seed: int = 42):
        self.onehot_max_levels = onehot_max_levels
        self.seed = seed

    def fit(self, X: pd.DataFrame, y=None):
        self._fit_columns(X)
        self.ct_ = self._make_ct().fit(self._prep(X), y)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):
        # TargetEncoder.fit_transform cross-fits; fit().transform() would not, so keep this path
        self._fit_columns(X)
        self.ct_ = self._make_ct()
        return self.ct_.fit_transform(self._prep(X), y)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.ct_.transform(self._prep(X))

    def get_feature_names_out(self, input_features=None):
        return self.ct_.get_feature_names_out()

    def _fit_columns(self, X: pd.DataFrame) -> None:
        cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.num_cols_ = [c for c in X.columns if c not in cats]
        self.low_card_cols_ = [c for c in cats if X[c].nunique() <= self.onehot_max_levels]
        self.high_card_cols_ = [c for c in cats if c not in self.low_card_cols_]

    def _make_ct(self) -> ColumnTransformer:
        parts = []
        if self.num_cols_:
            parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                           ("scale", StandardScaler())]), self.num_cols_))
        if self.low_card_cols_:
            parts.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                          self.low_card_cols_))
        if self.high_card_cols_:
            parts.append(("target", Pipeline([("encode", TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=self.seed))),
                                              ("scale", StandardScaler())]), self.high_card_cols_))
        return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.low_card_cols_ + self.high_card_cols_:
            X[c] = X[c].astype(object).where(X[c].notna(), MISSING_LEVEL).astype(str)
        return X


def make_preprocessor(variant: str = "tree", feature_options: dict[str, Any] | None = None,
                      seed: int = 42) -> BaseEstimator:
    """Unfitted preprocessing for one model family. ``feature_options`` go to ``TabularFeatures``."""
    opts = feature_options or {}
    if variant == "tree":
        return TabularFeatures(**opts)
    if variant == "linear":
        return Pipeline([("generate", TabularFeatures(**opts)), ("encode", LinearEncoder(seed=seed))])
    raise ValueError(f"unknown pipeline variant {variant!r}, expected one of {VARIANTS}")
