"""Profiler v2 rules (docs/pipeline.md Phase 2, issue #10)."""

import numpy as np
import pandas as pd

from src.pipeline.profile import build_profile, infer_type, stratified_sample


def test_id_rule_needs_almost_unique_integers_or_text():
    n = 1000
    rng = np.random.default_rng(0)
    assert infer_type(pd.Series(range(n))) == "id"                                   # 1, 2, 3 … row number
    assert infer_type(pd.Series([f"C{i}" for i in range(n)])) == "id"
    assert infer_type(pd.Series(rng.normal(size=n))) == "numeric"                     # unique floats are measurements
    almost = [f"C{i}" for i in range(n - 20)] + ["C0"] * 20                          # 98 % distinct
    assert infer_type(pd.Series(almost)) == "categorical"
    assert infer_type(pd.Series([f"C{i}" for i in range(30)])) == "categorical"      # too few rows to tell


def test_ballast_is_marked_not_removed(tiny_df):
    df = tiny_df.assign(qty_copy=tiny_df["qty"])
    p = build_profile(df, "label", "row_id")
    reasons = {d.column: d.reason for d in p.drop_candidates}
    assert reasons["constant"] == "constant"
    assert reasons["qty_copy"] == "identical"
    assert p.n_rows == len(df)                                  # no rows removed
    assert {c.name for c in p.columns} >= {"constant", "qty_copy"}  # columns still profiled
    assert set(p.drop) == set(reasons)


def test_duplicate_rows_are_counted_with_label_conflicts(tiny_df):
    dup = tiny_df.iloc[:5].assign(row_id=[f"D{i}" for i in range(5)])
    dup.loc[dup.index[0], "label"] = "C" if dup["label"].iloc[0] != "C" else "A"   # one conflicting copy
    df = pd.concat([tiny_df, dup], ignore_index=True)
    p = build_profile(df, "label", "row_id")
    assert p.duplicates.exact_rows == 5
    assert p.duplicates.groups == 5
    assert p.duplicates.conflicting_label_groups == 1
    assert p.n_rows == len(df)


def test_missing_pattern_groups_columns_missing_together(tiny_df):
    df = tiny_df.assign(optional_note=np.where(tiny_df["optional_code"].isna(), None, "N"))
    p = build_profile(df, "label", "row_id")
    assert ["optional_code", "optional_note"] in p.quality.missing_patterns


def _test_set(df: pd.DataFrame, new_wave_share: float) -> pd.DataFrame:
    test = df.drop(columns=["label"]).sample(200, random_state=1).reset_index(drop=True)
    n_new = int(len(test) * new_wave_share)
    test.loc[: n_new - 1, "batch_wave"] = [f"NEW{i // 10}" for i in range(n_new)]
    return test


def test_known_test_groups_keep_stratified_split(tiny_df):
    p = build_profile(tiny_df, "label", "row_id", test=_test_set(tiny_df, 0.0))
    assert p.cv_strategy.kind == "stratified"
    assert p.cv_strategy.robustness_group_column == "batch_wave"
    assert p.quality.test_overlap.test_rows == 200
    assert "batch_wave" not in p.quality.test_overlap.unseen_share


def test_new_test_groups_make_split_grouped(tiny_df):
    p = build_profile(tiny_df, "label", "row_id", test=_test_set(tiny_df, 0.5))
    assert p.cv_strategy.kind == "stratified_group" and p.cv_strategy.group_column == "batch_wave"
    assert p.quality.test_overlap.unseen_share["batch_wave"] == 0.5


def test_few_new_test_groups_stay_stratified(tiny_df):
    p = build_profile(tiny_df, "label", "row_id", test=_test_set(tiny_df, 0.1))
    assert p.cv_strategy.kind == "stratified"


def test_test_rows_found_in_train_are_reported(tiny_df):
    test = tiny_df.drop(columns=["label"]).iloc[:100].assign(row_id=[f"T{i}" for i in range(100)])
    p = build_profile(tiny_df, "label", "row_id", test=test)
    assert p.quality.test_overlap.rows_in_train == 1.0


def test_scope_samples_above_budget_and_keeps_rare_classes(tiny_df):
    p = build_profile(tiny_df, "label", "row_id", max_rows=300)
    assert p.scope.sampled and p.scope.rows_used == 300 and p.scope.rows_labelled == 600
    sample = stratified_sample(tiny_df, "label", p.scope.rows_used, seed=42)
    assert set(sample["label"]) == set(tiny_df["label"])
    assert abs(len(sample) - 300) < 30

    full = build_profile(tiny_df, "label", "row_id")
    assert not full.scope.sampled and full.scope.rows_used == 600


def test_scope_samples_above_memory_budget(tiny_df):
    p = build_profile(tiny_df, "label", "row_id", max_memory_mb=0.01)
    assert p.scope.sampled and p.scope.rows_used < 600
    assert "MB" in p.scope.reason
