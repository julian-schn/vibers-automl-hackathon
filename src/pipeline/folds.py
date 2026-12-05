"""Fixed CV folds shared by every experiment (Phase 3)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.schemas.profile import CVStrategy


def make_folds(y: pd.Series, cv: CVStrategy, groups: pd.Series | None = None,
               n_splits: int | None = None, seed: int = 42) -> np.ndarray:
    """Return an array fold[i] in [0, n_splits) for every row."""
    k = n_splits or cv.n_splits
    folds = np.full(len(y), -1, dtype=int)
    if cv.kind == "stratified_group":
        if groups is None:
            raise ValueError("stratified_group CV needs groups")
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = splitter.split(np.zeros(len(y)), y, groups)
    else:
        min_count = int(y.value_counts().min())
        splitter = StratifiedKFold(n_splits=min(k, max(2, min_count)), shuffle=True, random_state=seed)
        splits = splitter.split(np.zeros(len(y)), y)
    for i, (_, val_idx) in enumerate(splits):
        folds[val_idx] = i
    return folds
