"""Reusable, data-agnostic feature transforms (Phase 3).

Everything learned (kept columns, category levels, which columns get missing flags)
is learned in ``fit``, so wrapping this in a Pipeline keeps it inside the CV fold.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.pipeline.dates import date_format, parse_dates

FAR_FUTURE_YEAR = 2090  # e.g. 2099-12-31 = evergreen / open-ended


class TabularFeatures(BaseEstimator, TransformerMixin):
    """Drop columns, add missing flags and date intervals, set categorical dtypes.

    Output is a DataFrame suitable for LightGBM / CatBoost native categorical handling.
    """

    def __init__(self, drop: list[str] | None = None, date_columns: list[str] | None = None,
                 date_intervals: bool = True, missing_flags: bool = True):
        self.drop = drop
        self.date_columns = date_columns
        self.date_intervals = date_intervals
        self.missing_flags = missing_flags

    def fit(self, X: pd.DataFrame, y=None):
        X = X.drop(columns=[c for c in (self.drop or []) if c in X.columns])
        self.dates_ = [c for c in (self.date_columns or []) if c in X.columns]
        self.date_formats_ = {c: date_format(X[c]) for c in self.dates_}
        self.missing_cols_ = [c for c in X.columns if X[c].isna().any()] if self.missing_flags else []
        rest = [c for c in X.columns if c not in self.dates_]
        self.cat_cols_ = [c for c in rest if not pd.api.types.is_numeric_dtype(X[c])]
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.cat_cols_}
        self.num_cols_ = [c for c in rest if c not in self.cat_cols_]
        self.feature_names_out_ = list(self._transform(X.head(2)).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[c for c in (self.drop or []) if c in X.columns])
        return self._transform(X)[self.feature_names_out_] if hasattr(self, "feature_names_out_") \
            else self._transform(X)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for c in self.num_cols_:
            out[c] = pd.to_numeric(X[c], errors="coerce") if c in X else pd.Series(np.nan, index=X.index)
        for c in self.cat_cols_:
            s = X[c].astype("string") if c in X else pd.Series(pd.NA, index=X.index, dtype="string")
            s = s.where(s.isin(self.categories_[c]))  # unseen levels -> missing
            out[c] = pd.Categorical(s, categories=self.categories_[c])
        parsed = {c: parse_dates(X[c], self.date_formats_.get(c)) if c in X else pd.Series(pd.NaT, index=X.index)
                  for c in self.dates_}
        days = {c: (d - pd.Timestamp("1970-01-01")).dt.days.astype("float") for c, d in parsed.items()}
        for c, d in parsed.items():
            far = d.dt.year >= FAR_FUTURE_YEAR
            out[c] = days[c].where(~far)  # evergreen dates are not real timestamps
            out[f"{c}__far_future"] = far.astype("int8")
        if self.date_intervals:
            for a, b in combinations(self.dates_, 2):
                out[f"{b}__minus__{a}"] = out[b] - out[a]
        for c in self.missing_cols_:
            out[f"{c}__missing"] = (X[c].isna() if c in X else pd.Series(True, index=X.index)).astype("int8")
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
