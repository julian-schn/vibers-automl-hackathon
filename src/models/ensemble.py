"""Phase 4 step 7: mean of the top 2 models' probabilities (Beschluss #23, no stacking)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class MeanEnsemble(ClassifierMixin, BaseEstimator):
    """Fits a clone of every member (each a full preprocessing + model Pipeline) and averages
    ``predict_proba`` over the union of their classes. Saved with ``joblib`` like any model."""

    def __init__(self, members: list | None = None):
        self.members = members

    def fit(self, X: pd.DataFrame, y):
        self.members_ = [clone(m).fit(X, y) for m in self.members]
        self.classes_ = np.array(sorted({str(c) for m in self.members_ for c in m.classes_}))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(X), len(self.classes_)))
        pos = {c: i for i, c in enumerate(self.classes_)}
        for m in self.members_:
            out[:, [pos[str(c)] for c in m.classes_]] += m.predict_proba(X)
        return out / len(self.members_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]
