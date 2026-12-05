import pandas as pd

from src.features.transforms import TabularFeatures
from src.pipeline.profile import detect_date_columns


def test_categories_learned_on_fit_only(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    train, val = X.iloc[:300].copy(), X.iloc[300:].copy()
    train["category"] = "X"
    t = TabularFeatures(date_columns=detect_date_columns(X)).fit(train)
    out = t.transform(val)
    assert list(out["category"].cat.categories) == ["X"]
    assert out.loc[val["category"] != "X", "category"].isna().all()


def test_date_intervals_and_missing_flags(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    out = TabularFeatures(date_columns=["start_date", "end_date"]).fit_transform(X)
    assert "end_date__minus__start_date" in out
    assert (out["end_date__minus__start_date"] >= 10).all()
    assert "optional_code__missing" in out


def test_far_future_dates_are_flagged_not_numeric():
    X = pd.DataFrame({"d": ["2021-01-01", "2099-12-31"]})
    out = TabularFeatures(date_columns=["d"]).fit_transform(X)
    assert out["d__far_future"].tolist() == [0, 1]
    assert pd.isna(out["d"].iloc[1])


def test_transform_output_columns_stable(tiny_df):
    X = tiny_df.drop(columns=["row_id", "label"])
    t = TabularFeatures(drop=["constant"], date_columns=["start_date", "end_date"]).fit(X)
    no_missing = X.assign(optional_code="OPT")
    assert list(t.transform(no_missing).columns) == list(t.transform(X).columns)
    assert "constant" not in t.transform(X)


def test_non_iso_dates_detected_and_parsed():
    from src.pipeline.dates import date_format
    from src.pipeline.profile import infer_type

    de = pd.Series(["05.12.2026", "31.01.2025", "01.02.2024"])
    us = pd.Series(["12/31/2025", "01/02/2024"])
    assert infer_type(de) == "date" and date_format(de) == "%d.%m.%Y"
    assert date_format(us) == "%m/%d/%Y"
    assert date_format(pd.Series(["DC_01", "DC_02"])) is None

    X = pd.DataFrame({"a": ["01.01.2025", "11.01.2025"], "b": ["05.01.2025", "05.01.2025"]})
    out = TabularFeatures(date_columns=["a", "b"]).fit_transform(X)
    assert out["b__minus__a"].tolist() == [4.0, -6.0]
