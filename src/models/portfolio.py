"""Model portfolio for Phase 4 screening (docs/pipeline.md, Phase 4 steps 3-4).

Turns catalog rows (``configs/model_catalog.yaml``) into ready-to-train candidates:
estimator built from the catalog ``class`` path, default params with the rare-class settings
(Beschluss #11), and the matching pipeline variant. Screening order is cheap -> expensive.

Variant per model: ``categorical: true`` -> ``tree`` (native categoricals and NaN),
otherwise ``linear`` (imputed, encoded, scaled dense matrix). ExtraTrees takes the ``linear``
variant because sklearn trees need numeric input; the scaling is harmless for trees.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.models.catalog import CatalogEntry, load_catalog
from src.models.train_cv import CVResult, DEFAULT_PARAMS

SPEED_RANK = {"fast": 0, "medium": 1, "slow": 2}
TOP_K = 2  # top candidates that go on to tuning (#16)
CATEGORY_MISSING = "__missing__"


@dataclass
class Candidate:
    name: str
    variant: str
    params: dict[str, Any]
    entry: CatalogEntry = field(repr=False)

    def estimator(self) -> ClassifierMixin:
        return build_estimator(self.entry, self.params)


def variant_for(entry: CatalogEntry) -> str:
    return "tree" if entry.categorical else "linear"


def default_params(name: str, preset: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Default constructor params per catalog model, incl. rare-class settings (Beschluss #11)."""
    n_trees = int(preset.get("n_estimators", 400))
    if name == "lightgbm":
        # DEFAULT_PARAMS: class_weight balanced, min_child_samples 5, max_delta_step cap (see train_cv)
        return {**DEFAULT_PARAMS, "n_estimators": n_trees, "random_state": seed, "n_jobs": -1, "verbose": -1}
    if name == "logreg":
        return {"class_weight": "balanced", "max_iter": 500, "random_state": seed}
    if name == "catboost":
        # many classes make CatBoost's MultiClass loss expensive: iterations capped per preset
        return {"iterations": int(preset.get("catboost_iterations", n_trees)), "depth": 6,
                "auto_class_weights": "SqrtBalanced", "random_seed": seed, "thread_count": -1,
                "verbose": 0, "allow_writing_files": False}
    if name == "extratrees":
        # fully grown trees on all rows get large: cap the forest at 200 trees
        return {"n_estimators": min(n_trees, 200), "class_weight": "balanced", "min_samples_leaf": 2,
                "n_jobs": -1, "random_state": seed}
    return {}


def _import(path: str) -> type:
    module, _, cls = path.rpartition(".")
    return getattr(importlib.import_module(module), cls)


def build_estimator(entry: CatalogEntry | str, params: dict[str, Any] | None = None) -> ClassifierMixin:
    """Instantiate the catalog ``class`` with ``params``; CatBoost gets the categorical adapter."""
    if isinstance(entry, str):
        entry = catalog_entry(entry)
    est = _import(entry.cls)(**(params or {}))
    return NativeCategorical(est) if entry.cls.startswith("catboost.") else est


def catalog_entry(name: str, catalog: list[CatalogEntry] | None = None) -> CatalogEntry:
    for e in catalog or load_catalog():
        if e.name == name:
            return e
    raise KeyError(f"model {name!r} not in the model catalog")


def screening_order(names: list[str], catalog: list[CatalogEntry] | None = None
                    ) -> tuple[list[CatalogEntry], list[str]]:
    """Catalog rows for ``names``, cheap -> expensive (catalog order breaks ties), plus unknown names."""
    catalog = catalog or load_catalog()
    by_name = {e.name: e for e in catalog}
    known = [by_name[n] for n in dict.fromkeys(names) if n in by_name]
    unknown = [n for n in names if n not in by_name]
    pos = {e.name: i for i, e in enumerate(catalog)}
    return sorted(known, key=lambda e: (SPEED_RANK[e.speed], pos[e.name])), unknown


def plan_candidates(names: list[str], preset: dict[str, Any], seed: int = 42,
                    catalog: list[CatalogEntry] | None = None) -> tuple[list[Candidate], list[str]]:
    entries, unknown = screening_order(names, catalog)
    return [Candidate(e.name, variant_for(e), default_params(e.name, preset, seed), e) for e in entries], unknown


def top_k(results: list[CVResult], k: int = TOP_K) -> list[CVResult]:
    """Best ``k`` by CV Macro-F1; ties go to the earlier (cheaper) candidate."""
    order = sorted(range(len(results)), key=lambda i: (-results[i].metrics["macro_f1"], i))
    return [results[i] for i in order[:k]]


class NativeCategorical(ClassifierMixin, BaseEstimator):
    """Hand non-numeric columns to CatBoost as ``cat_features`` (decided in ``fit``, per fold).

    CatBoost does not read pandas ``category`` dtype on its own; it wants the column list and
    string values. Missing values become one ``__missing__`` level.
    """

    def __init__(self, estimator: Any = None):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y, **fit_params):
        self.cat_cols_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.estimator_ = clone(self.estimator).set_params(cat_features=self.cat_cols_)
        self.estimator_.fit(self._prep(X), np.asarray(y), **fit_params)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(self._prep(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]

    @property
    def feature_importances_(self) -> np.ndarray:
        return np.asarray(self.estimator_.get_feature_importance())

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_cols_:
            X[c] = X[c].astype(object).where(X[c].notna(), CATEGORY_MISSING).astype(str)
        return X
