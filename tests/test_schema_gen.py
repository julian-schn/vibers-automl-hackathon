"""Phase 2 step 7 (issue #11): the generated pandera schema.py checks new data."""

import pytest
from pandera.errors import SchemaError, SchemaErrors

from src.pipeline.profile import build_profile
from src.pipeline.schema import load_schema, write_schema


@pytest.fixture
def schema(tiny_df, tmp_path):
    train, test = tiny_df.iloc[:450], tiny_df.iloc[450:].drop(columns="label")
    p = build_profile(train, "label", "row_id", test=test)
    mod = load_schema(write_schema(tmp_path / "schema.py", train, p, test=test, run_id="run_x"))
    return mod, train, test


def test_schema_accepts_train_and_test_features(schema):
    mod, train, test = schema
    assert "label" not in mod.SCHEMA.columns and "row_id" in mod.SCHEMA.columns
    mod.validate(train.drop(columns="label"))
    mod.validate(test)
    mod.validate(train)                                   # extra columns (the target) are allowed
    assert mod.SCHEMA.columns["optional_code"].nullable and not mod.SCHEMA.columns["qty"].nullable


def test_schema_rejects_missing_column_and_wrong_dtype(schema):
    mod, _, test = schema
    with pytest.raises((SchemaError, SchemaErrors)):
        mod.validate(test.drop(columns="qty"))
    with pytest.raises((SchemaError, SchemaErrors)):
        mod.validate(test.assign(qty="lots"))
    with pytest.raises((SchemaError, SchemaErrors)):
        mod.validate(test.assign(category=1))
    with pytest.raises((SchemaError, SchemaErrors)):
        mod.validate(test.assign(start_date="not a date"))
    with pytest.raises((SchemaError, SchemaErrors)):
        mod.validate(test.assign(flag=0.5))               # integer column


def test_unknown_category_only_warns(schema):
    mod, _, test = schema
    with pytest.warns(UserWarning):
        mod.validate(test.assign(category="NEW"))
