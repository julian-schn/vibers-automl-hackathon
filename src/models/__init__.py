"""Runnable CPU classifier configurations and their matching preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline.baseline_model import build_pipeline, preprocess_dates
from src.features import RetailForestFeatures, TabularFeatures


@dataclass(frozen=True)
class Candidate:
    family: str
    weighted: bool = False
    regularized: bool = False

    def parameters(self, seed: int, threads: int) -> dict:
        if self.family == "catboost":
            return {
                "iterations": 60 if self.regularized else 120,
                "depth": 4 if self.regularized else 6,
                "learning_rate": 0.15, "random_seed": seed, "thread_count": threads,
                "max_ctr_complexity": 1, "task_type": "CPU", "verbose": False, "allow_writing_files": False,
            }
        if self.family == "logistic_regression":
            return {"max_iter": 500, "solver": "lbfgs", "random_state": seed}
        return {
            "n_estimators": 160 if self.family == "random_forest" else 96,
            "max_depth": 24, "max_features": 0.7 if self.family == "random_forest" else 0.9,
            "min_samples_leaf": 2 if self.regularized else 1,
            "n_jobs": threads, "random_state": seed,
        }

    @property
    def preprocessing(self) -> str:
        return {
            "catboost": "native_categoricals",
            "logistic_regression": "scaled_numeric_sparse_one_hot",
        }.get(self.family, "ordinal_categorical_tree")

    def describe(self, seed: int, threads: int) -> dict:
        return {
            "family": self.family, "preprocessing": self.preprocessing,
            "class_weighting": "mild_inverse_frequency" if self.weighted else "none",
            "parameters": self.parameters(seed, threads),
        }


def candidates(labels: pd.Series, profile: dict | None = None) -> dict[str, Candidate]:
    """The available configurations, ordered for a sensible no-LLM fallback."""
    available = {"random_forest": Candidate("random_forest")}
    # Cheap, bounded nonlinear and linear alternatives are available without optional libraries.
    extra = {"extra_trees": Candidate("extra_trees")}
    linear = {"logistic_regression": Candidate("logistic_regression")}
    columns = profile.get("features", []) if profile else []
    max_cardinality = max((item["distinct"] for item in columns if item["kind"] == "categorical"), default=0)
    try:
        from catboost import CatBoostClassifier
    except (ImportError, OSError):
        boosting = {}
    else:
        boosting = {"catboost_shallow": Candidate("catboost", regularized=True)}

    if max_cardinality >= 32:
        available.update(boosting)

    # A small numeric dataset can use the inexpensive linear contrast first.
    if profile and profile["rows"] <= 10_000 and max_cardinality == 0:
        available.update(linear)
        available.update(extra)
    else:
        available.update(extra)
        available.update(linear)
    available.update(boosting)

    support = labels.value_counts()
    if support.max() >= 3 * support.min():
        available["random_forest_weighted"] = Candidate("random_forest", weighted=True)
        available["extra_trees_weighted"] = Candidate("extra_trees", weighted=True)
        if "catboost_shallow" in available:
            available["catboost_weighted"] = Candidate("catboost", weighted=True, regularized=True)
    return available


@dataclass
class Classifier:
    features: TabularFeatures | RetailForestFeatures
    estimator: object

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        predictions = self.estimator.predict(self.features.transform(frame))
        return np.asarray(predictions).ravel().astype(str)


def linear_pipeline(classifier: LogisticRegression) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categories = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    prep = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categories", categories, make_column_selector(dtype_exclude=np.number)),
    ], sparse_threshold=1.0)
    return Pipeline([("prep", prep), ("clf", classifier)])


def fit_candidate(
    model: Candidate, frame: pd.DataFrame, labels: pd.Series, *,
    retail: bool, seed: int, threads: int,
) -> Classifier:
    if retail and model.family == "random_forest" and RetailForestFeatures.required_columns <= set(frame.columns):
        features = RetailForestFeatures()
    else:
        features = TabularFeatures(retail=retail)
    transformed = features.fit_transform(frame)
    weights = None
    if model.weighted:
        counts = labels.value_counts()
        weights = labels.map((len(labels) / (len(counts) * counts)) ** 0.5).to_numpy()

    parameters = model.parameters(seed, threads)
    if model.family == "catboost":
        from catboost import CatBoostClassifier, CatBoostError

        estimator = CatBoostClassifier(cat_features=features.categorical_, **parameters)
        try:
            estimator.fit(transformed, labels, sample_weight=weights)
        except CatBoostError as error:
            raise ValueError(f"CatBoost could not fit this fold: {error}") from error
    else:
        if model.family == "logistic_regression":
            estimator = linear_pipeline(LogisticRegression(**parameters))
        else:
            classifier = RandomForestClassifier if model.family == "random_forest" else ExtraTreesClassifier
            estimator = build_pipeline(transformed).set_params(clf=classifier(**parameters))
        fit_params = {"clf__sample_weight": weights} if weights is not None else {}
        estimator.fit(transformed, labels, **fit_params)
    return Classifier(features, estimator)


def reference_tree(
    development: pd.DataFrame, labels: pd.Series, holdout: pd.DataFrame, *, retail: bool,
) -> np.ndarray:
    if retail:
        train_features = preprocess_dates(development)
        holdout_features = preprocess_dates(holdout)
    else:
        transform = TabularFeatures()
        train_features = transform.fit_transform(development)
        holdout_features = transform.transform(holdout)
    classifier = build_pipeline(train_features).fit(train_features, labels)
    return classifier.predict(holdout_features)
