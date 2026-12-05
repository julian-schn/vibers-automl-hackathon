"""Fold-fitted preprocessing for mixed tabular inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from baseline.baseline_model import DATE_COLS
from src.data import date_columns


class TabularFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, retail: bool = False):
        self.retail = retail

    def fit(self, frame: pd.DataFrame, y=None) -> TabularFeatures:
        # Keep rare values and meaningful missingness. Drop only strictly constant columns.
        self.columns_ = [column for column in frame if frame[column].nunique(dropna=False) > 1]
        if not self.columns_:
            raise ValueError("This training fold has no non-constant features.")
        self.dates_ = set(date_columns(frame))
        self.numeric_ = {
            column for column in self.columns_
            if pd.api.types.is_numeric_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
        }
        self.categorical_ = [
            column for column in self.columns_
            if column not in self.numeric_ and column not in self.dates_
        ]
        self.indicators_ = {column for column in self.columns_ if frame[column].isna().any()}
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = {}
        dates = {
            column: pd.to_datetime(frame[column], format="%Y-%m-%d", errors="coerce")
            for column in sorted(self.dates_)
        }
        reserved = set(self.columns_)

        def add_feature(name: str, values: pd.Series) -> None:
            while name in reserved:
                name += "_"
            reserved.add(name)
            columns[name] = values

        epoch = pd.Timestamp("1970-01-01")
        for column in self.columns_:
            raw = frame[column]
            if column in dates:
                values = (dates[column] - epoch).dt.days.astype(float)
            elif column in self.numeric_:
                values = pd.to_numeric(raw, errors="coerce").astype(float)
                if (values.isna() & raw.notna()).any():
                    raise ValueError(f"Expected numeric values in column: {column}.")
                values = values.replace([np.inf, -np.inf], np.nan)
            else:
                values = ("value:" + raw.astype("string")).fillna("missing:").astype(object)
            columns[column] = values
            if column in self.indicators_:
                absent = dates[column].isna() if column in dates else raw.isna()
                add_feature(f"{column}__missing", absent.astype("int8"))

        if self.retail and "store_delivery_date" in dates:
            delivery = dates["store_delivery_date"]
            for column in ("compliance_check_date", "sku_activation_date", "listing_effective_date"):
                if column in dates:
                    add_feature(f"{column}__days_to_delivery", (delivery - dates[column]).dt.days)
            if {"agreement_start_date", "agreement_end_date"} <= dates.keys():
                start, end = dates["agreement_start_date"], dates["agreement_end_date"]
                evergreen = end.eq(pd.Timestamp("2099-12-31"))
                in_agreement = delivery.ge(start) & delivery.le(end)
                add_feature("agreement__evergreen", evergreen.astype("int8"))
                add_feature("agreement__days_since_start", (delivery - start).dt.days)
                add_feature("agreement__days_until_end", (end - delivery).dt.days.mask(evergreen))
                add_feature(
                    "agreement__delivery_in_window",
                    in_agreement.astype(float).where(delivery.notna() & start.notna() & end.notna()),
                )
        return pd.DataFrame(columns, index=frame.index)



class RetailForestFeatures(TransformerMixin, BaseEstimator):
    """The feature recipe used for the measured Random Forest notebook run."""

    required_columns = frozenset({
        *DATE_COLS, "buying_office_id", "distribution_center_id", "safety_stock_qty",
    })

    def fit(self, frame: pd.DataFrame, y=None) -> RetailForestFeatures:
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.loc[:, self.feature_names_in_].copy()
        dates = {
            column: pd.to_datetime(result[column], format="%Y-%m-%d", errors="coerce")
            for column in DATE_COLS
        }
        epoch = pd.Timestamp("1970-01-01")
        for column, parsed in dates.items():
            result[column] = (parsed - epoch).dt.days

        delivery = dates["store_delivery_date"]
        start, end = dates["agreement_start_date"], dates["agreement_end_date"]
        evergreen = end.eq(pd.Timestamp("2099-12-31"))
        result["days_check_to_delivery"] = (delivery - dates["compliance_check_date"]).dt.days
        result["days_listing_to_delivery"] = (delivery - dates["listing_effective_date"]).dt.days
        result["days_since_agreement_start"] = (delivery - start).dt.days
        result["days_until_agreement_end"] = (end - delivery).dt.days.mask(evergreen)
        result["evergreen_agreement"] = evergreen.astype(int)
        result["delivery_in_agreement"] = (delivery.ge(start) & delivery.le(end)).astype(int)
        result["different_buying_office_and_dc"] = (
            result["buying_office_id"].ne(result["distribution_center_id"]).astype(int)
        )
        for column in ("compliance_check_date", "wave_lock_date", "safety_stock_qty"):
            result[f"{column}_missing"] = result[column].isna().astype(int)
        for column in result.select_dtypes(exclude=np.number):
            values = result[column].astype(object)
            result[column] = values.where(values.notna(), np.nan)
        return result
