"""Model training on fixed folds (Phase 4). One function, seeded, CPU-only.

LightGBM on the ``tree`` variant is the default. Pass ``estimator`` + ``variant`` to train any
sklearn classifier (e.g. LogisticRegression on ``linear``) through the same CV loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.pipeline import Pipeline

from src.evaluation.score import score
from src.features.variants import make_preprocessor

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "max_bin": 63,
    "min_child_samples": 5,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    # Caps each leaf's raw output. Without it, a leaf with tiny hessian (rare class, probabilities
    # near 0/1, min_child_samples 5, default min_sum_hessian 1e-3) takes a Newton step of 1e5 and
    # the multiclass model diverges (Macro-F1 ~0.15 for class_weight=None, #15). Healthy models
    # stay below |leaf| ~8, so the cap does not bind for them.
    "max_delta_step": 10.0,
}


@dataclass
class CVResult:
    params: dict[str, Any]
    oof_proba: np.ndarray
    oof_pred: np.ndarray
    classes: list[str]
    metrics: dict[str, float]
    per_class: dict[str, dict]
    fold_macro_f1: list[float]
    seconds: float
    feature_options: dict[str, Any] = field(default_factory=dict)
    variant: str = "tree"
    model: str = "lightgbm"  # catalog name (configs/model_catalog.yaml)


def build_pipeline(estimator: ClassifierMixin, features: dict[str, Any], variant: str = "tree",
                   seed: int = 42) -> Pipeline:
    """Unfitted preprocessing variant + a fresh clone of ``estimator``."""
    return Pipeline([("features", make_preprocessor(variant, features, seed)), ("model", clone(estimator))])


def build_model(params: dict[str, Any], features: dict[str, Any], seed: int = 42,
                variant: str = "tree", estimator: ClassifierMixin | None = None) -> Pipeline:
    """LightGBM with ``params`` unless an ``estimator`` is given (then ``params`` is ignored)."""
    if estimator is None:
        estimator = lgb.LGBMClassifier(**{**DEFAULT_PARAMS, **params}, random_state=seed, n_jobs=-1, verbose=-1)
    return build_pipeline(estimator, features, variant, seed)


def train_cv(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, params: dict[str, Any],
             features: dict[str, Any], seed: int = 42, variant: str = "tree",
             estimator: ClassifierMixin | None = None) -> CVResult:
    t0 = time.perf_counter()
    y = y.astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True)
    classes = sorted(y.unique())
    proba = np.zeros((len(y), len(classes)))
    fold_f1 = []
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        model = build_model(params, features, seed, variant, estimator).fit(X[tr], y[tr])
        cols = [classes.index(c) for c in model.classes_]
        proba[np.ix_(va, cols)] = model.predict_proba(X[va])
        fold_pred = np.array(classes)[proba[va].argmax(1)]
        fold_f1.append(score(y[va], fold_pred)["metrics"]["macro_f1"])
    pred = np.array(classes)[proba.argmax(1)]
    result = score(y, pred)
    return CVResult(
        params=params, oof_proba=proba, oof_pred=pred, classes=classes,
        metrics=result["metrics"], per_class=result["per_class"],
        fold_macro_f1=fold_f1, seconds=round(time.perf_counter() - t0, 1), feature_options=features,
        variant=variant,
    )


def fit_full(X: pd.DataFrame, y: pd.Series, params: dict[str, Any], features: dict[str, Any],
             seed: int = 42, variant: str = "tree", estimator: ClassifierMixin | None = None) -> Pipeline:
    return build_model(params, features, seed, variant, estimator).fit(X, y.astype(str))
