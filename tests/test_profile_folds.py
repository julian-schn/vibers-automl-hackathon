import numpy as np
import pandas as pd

from src.pipeline.folds import make_folds
from src.pipeline.profile import build_profile


def test_profile_detects_types_drop_and_groups(tiny_df):
    p = build_profile(tiny_df, "label", "row_id")
    types = {c.name: c.type for c in p.columns}
    assert types["start_date"] == "date" and types["flag"] == "binary" and types["qty"] == "numeric"
    assert "constant" in p.drop
    assert p.cv_strategy.kind == "stratified_group" and p.cv_strategy.group_column == "batch_wave"
    assert p.target.n_classes == 3
    assert "label" not in {c.name for c in p.columns}


def test_group_folds_keep_groups_together(tiny_df):
    p = build_profile(tiny_df, "label", "row_id")
    folds = make_folds(tiny_df["label"], p.cv_strategy, tiny_df["batch_wave"], n_splits=3)
    assert (folds >= 0).all()
    per_group = pd.Series(folds).groupby(tiny_df["batch_wave"].values).nunique()
    assert (per_group == 1).all()


def test_folds_are_deterministic(tiny_df):
    p = build_profile(tiny_df, "label", "row_id")
    a = make_folds(tiny_df["label"], p.cv_strategy, tiny_df["batch_wave"], n_splits=3, seed=42)
    b = make_folds(tiny_df["label"], p.cv_strategy, tiny_df["batch_wave"], n_splits=3, seed=42)
    assert np.array_equal(a, b)
