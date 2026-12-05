"""LightGBM training on fixed folds (Phase 4). One function, seeded, CPU-only."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluation.score import score
from src.features.transforms import TabularFeatures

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


def build_model(params: dict[str, Any], features: dict[str, Any], seed: int = 42) -> Pipeline:
    clf = lgb.LGBMClassifier(**{**DEFAULT_PARAMS, **params}, random_state=seed, n_jobs=-1, verbose=-1)
    return Pipeline([("features", TabularFeatures(**features)), ("model", clf)])


def train_cv(X: pd.DataFrame, y: pd.Series, folds: np.ndarray, params: dict[str, Any],
             features: dict[str, Any], seed: int = 42) -> CVResult:
    t0 = time.perf_counter()
    y = y.astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True)
    classes = sorted(y.unique())
    proba = np.zeros((len(y), len(classes)))
    fold_f1 = []
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        model = build_model(params, features, seed).fit(X[tr], y[tr])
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
    )


def fit_full(X: pd.DataFrame, y: pd.Series, params: dict[str, Any], features: dict[str, Any],
             seed: int = 42) -> Pipeline:
    return build_model(params, features, seed).fit(X, y.astype(str))
