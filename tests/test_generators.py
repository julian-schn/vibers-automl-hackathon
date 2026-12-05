"""Generic feature generators (issue #12): each fires only when applicable, none reads the target."""

import numpy as np
import pandas as pd

from src.features import generators as gen
from src.features.transforms import TabularFeatures


def test_date_diffs_need_two_dates():
    one = {"a": pd.Series([1.0, 2.0])}
    assert gen.date_diffs(one) == {}
    three = {"a": pd.Series([1.0]), "b": pd.Series([4.0]), "c": pd.Series([10.0])}
    out = gen.date_diffs(three)
    assert set(out) == {"b__minus__a", "c__minus__a", "c__minus__b"}
    assert out["c__minus__a"].iloc[0] == 9.0


def test_missing_flags_only_for_given_columns():
    X = pd.DataFrame({"a": [1, None], "b": [1, 2]})
    assert gen.missing_flags(X, []) == {}
    assert gen.missing_flags(X, ["a"])["a__missing"].tolist() == [0, 1]


def test_equality_pairs_need_shared_vocabulary_and_variation():
    X = pd.DataFrame({
        "ordered": [10, 20, 30, 40, 50, 60],
        "delivered": [10, 20, 30, 40, 55, 60],     # mostly equal -> informative pair
        "copy": [10, 20, 30, 40, 50, 60],          # identical to ordered -> constant flag, skipped
        "colour": ["red", "blue", "red", "green", "blue", "red"],  # unrelated vocabulary
    })
    pairs = gen.find_equality_pairs(X, ["ordered", "delivered", "copy", "colour"])
    assert ("ordered", "delivered") in pairs
    assert ("ordered", "copy") not in pairs
    assert not any("colour" in p for p in pairs)
    flag = gen.equality_flags(X, [("ordered", "delivered")])["ordered__eq__delivered"]
    assert flag.tolist() == [1, 1, 1, 1, 0, 1]


def test_equality_pairs_not_applicable_without_overlap():
    X = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
    assert gen.find_equality_pairs(X, ["a", "b"]) == []


def test_frequency_encoding_learned_on_fit_data_only():
    train = pd.DataFrame({"c": ["a", "a", "b", "c"], "two": ["y", "n", "y", "n"]})
    freqs = gen.fit_frequencies(train, ["c", "two"])
    assert "two" not in freqs                      # fewer than 3 levels: not applicable
    out = gen.frequency_encoding(pd.DataFrame({"c": ["a", "c", "unseen", None]}), freqs)["c__freq"]
    assert out.tolist() == [0.5, 0.25, 0.0, 0.0]


def test_far_future_flag():
    parsed = {"d": pd.to_datetime(pd.Series(["2021-01-01", "2099-12-31"]))}
    assert gen.far_future_flags(parsed)["d__far_future"].tolist() == [0, 1]


def test_origins_cover_every_generator(tiny_df):
    # dates are compared by date_diff, not eq flags; use a categorical pair that is mostly equal
    X = tiny_df.drop(columns=["row_id", "label"]).assign(
        category_seen=lambda d: np.where(np.arange(len(d)) % 7 == 0, "Z", d["category"]))
    t = TabularFeatures(date_columns=["start_date", "end_date"]).fit(X)
    origins = set(t.feature_origins().values())
    assert {"raw", "date_diff", "special_value", "missing_flag", "frequency", "eq_flag"} <= origins


def test_generators_ignore_the_target(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    y = tiny_df["label"]
    a = TabularFeatures(date_columns=["start_date", "end_date"]).fit(X, y).transform(X)
    b = TabularFeatures(date_columns=["start_date", "end_date"]).fit(X, y.sample(frac=1, random_state=1).values).transform(X)
    pd.testing.assert_frame_equal(a, b)


def test_fold_unseen_data_keeps_columns_stable(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    t = TabularFeatures(date_columns=["start_date", "end_date"]).fit(X.iloc[:300])
    val = X.iloc[300:].assign(category="NEW")
    out = t.transform(val)
    assert list(out.columns) == t.feature_names_out_
    assert (out["category__freq"] == 0).all()
