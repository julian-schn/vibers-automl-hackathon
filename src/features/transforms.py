"""Reusable, data-agnostic feature transforms (Phase 3).

Everything learned (kept columns, category levels, which columns get missing flags, which
column pairs get equality flags, level frequencies) is learned in ``fit``, so wrapping this in a
Pipeline keeps it inside the CV fold. The generators themselves live in ``generators.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import generators as gen
from src.features.spec import apply_ops
from src.pipeline.dates import date_format, parse_dates


class TabularFeatures(BaseEstimator, TransformerMixin):
    """Drop columns, run the generic generators, set categorical dtypes.

    Output is a DataFrame suitable for LightGBM / CatBoost native categorical handling.
    Numeric columns are downcast to float32 to keep memory small.
    """

    def __init__(self, drop: list[str] | None = None, date_columns: list[str] | None = None,
                 date_intervals: bool = True, missing_flags: bool = True,
                 equality_flags: bool = True, frequency_encoding: bool = True, extra: list[dict] | None = None):
        self.drop = drop
        self.date_columns = date_columns
        self.date_intervals = date_intervals
        self.missing_flags = missing_flags
        self.equality_flags = equality_flags
        self.frequency_encoding = frequency_encoding
        self.extra = extra  # validated LLM ops (src/features/spec.py), kept only after ablation

    def fit(self, X: pd.DataFrame, y=None):
        X = X.drop(columns=[c for c in (self.drop or []) if c in X.columns])
        self.dates_ = [c for c in (self.date_columns or []) if c in X.columns]
        self.date_formats_ = {c: date_format(X[c]) for c in self.dates_}
        self.missing_cols_ = [c for c in X.columns if X[c].isna().any()] if self.missing_flags else []
        rest = [c for c in X.columns if c not in self.dates_]
        self.cat_cols_ = [c for c in rest if not pd.api.types.is_numeric_dtype(X[c])]
        self.categories_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.cat_cols_}
        self.num_cols_ = [c for c in rest if c not in self.cat_cols_]
        # equality flags: categoricals and integer columns with more than two levels (not 0/1 flags)
        eq_cands = [c for c in self.cat_cols_ + [c for c in self.num_cols_ if pd.api.types.is_integer_dtype(X[c])]
                    if X[c].nunique() > 2]
        self.eq_pairs_ = gen.find_equality_pairs(X, eq_cands) if self.equality_flags else []
        self.freqs_ = gen.fit_frequencies(X, self.cat_cols_) if self.frequency_encoding else {}
        extra_dates = {c for op in (self.extra or []) if op["op"] == "date_diff" for c in (op["a"], op["b"])}
        self.extra_formats_ = {c: date_format(X[c]) for c in extra_dates if c in X}
        self.feature_names_out_ = list(self._transform(X.head(2)).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[c for c in (self.drop or []) if c in X.columns])
        return self._transform(X)[self.feature_names_out_] if hasattr(self, "feature_names_out_") \
            else self._transform(X)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for c in self.num_cols_:
            s = pd.to_numeric(X[c], errors="coerce") if c in X else pd.Series(np.nan, index=X.index)
            out[c] = s.astype("float32")
        for c in self.cat_cols_:
            s = X[c].astype("string") if c in X else pd.Series(pd.NA, index=X.index, dtype="string")
            s = s.where(s.isin(self.categories_[c]))  # unseen levels -> missing
            out[c] = pd.Categorical(s, categories=self.categories_[c])
        parsed = {c: parse_dates(X[c], self.date_formats_.get(c)) if c in X else pd.Series(pd.NaT, index=X.index)
                  for c in self.dates_}
        far = gen.far_future_flags(parsed)
        for c, d in parsed.items():
            days = (d - pd.Timestamp("1970-01-01")).dt.days.astype("float")
            out[c] = days.where(far[f"{c}__far_future"] == 0)  # evergreen dates are not real timestamps
        out.update(far)
        if self.date_intervals:
            out.update(gen.date_diffs({c: out[c] for c in self.dates_}))
        out.update(gen.missing_flags(X, self.missing_cols_))
        out.update(gen.equality_flags(X, self.eq_pairs_))
        out.update(gen.frequency_encoding(X, self.freqs_))
        out.update(apply_ops(X, self.extra or [], getattr(self, "extra_formats_", {})))
        return pd.DataFrame(out, index=X.index)

    def feature_origins(self) -> dict[str, str]:
        """Output feature -> generator that made it (raw, date_diff, missing_flag, eq_flag, …)."""
        return {f: gen.origin(f) for f in self.feature_names_out_}

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
