"""Phase 6 step 3 (issue #33): new data is checked against the run's schema.py before predicting."""

import io
import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src import store
from src.deploy.input_check import check_input
from src.pipeline.profile import build_profile
from src.pipeline.schema import write_schema


@pytest.fixture
def split(tiny_df):
    return tiny_df.iloc[:450], tiny_df.iloc[450:].drop(columns="label")


@pytest.fixture
def schema_path(split, tmp_path):
    train, test = split
    p = build_profile(train, "label", "row_id", test=test)
    return write_schema(tmp_path / "schema.py", train, p, test=test, run_id="run_x")


def _model(split, schema_path=None) -> str:
    """A saved model like deployment() writes; without schema_path it is an old (pre-#33) model."""
    train, _ = split
    model_id = store.new_id("mdl")
    mdir = store.model_dir(model_id)
    mdir.mkdir(parents=True)
    cols = [c for c in train.columns if c not in ("label", "row_id")]
    joblib.dump(DummyClassifier(strategy="prior").fit(train[cols], train["label"]), mdir / "model.joblib")
    store.write_json(mdir / "meta.json", {
        "model_id": model_id, "run_id": "run_x", "target": "label", "id_column": "row_id",
        "classes": ["A", "B", "C"], "metrics": {}, "params": {}, "drivers": [], "input_columns": cols,
        "class_weights": None, "created_at": "2026-12-05T00:00:00", "fit_seconds": 0.0,
    })
    if schema_path is not None:
        (mdir / "schema.py").write_bytes(schema_path.read_bytes())
    return model_id


def _csv(df) -> dict:
    return {"file": ("new.csv", io.BytesIO(df.to_csv(index=False).encode()))}


def test_clean_input_passes(split, schema_path):
    _, test = split
    assert check_input(test, schema_path).ok
    assert check_input(test, schema_path).warnings == []


def test_errors_and_warnings_are_separated(split, schema_path):
    _, test = split
    res = check_input(test.drop(columns="qty").assign(flag=0.5, extra=1), schema_path)
    assert "missing column 'qty'" in res.errors
    assert any("'flag'" in e for e in res.errors)
    assert any("extra" in w for w in res.warnings)


def test_unseen_category_is_warning_not_error(split, schema_path):
    _, test = split
    res = check_input(test.assign(category="NEW"), schema_path)
    assert res.ok
    assert any("'category'" in w and "NEW" in w for w in res.warnings)


def test_batch_predict_missing_column_returns_422(split, schema_path, outputs):
    from src.api.main import app

    _, test = split
    mid = _model(split, schema_path)
    r = TestClient(app).post(f"/models/{mid}/predict/batch", files=_csv(test.drop(columns="qty")))
    assert r.status_code == 422
    assert "missing column 'qty'" in r.json()["detail"]["errors"]


def test_predict_rows_warns_on_unseen_category(split, schema_path, outputs):
    from src.api.main import app

    _, test = split
    mid = _model(split, schema_path)
    rows = test.head(2).assign(category="NEW").astype(object).where(test.head(2).notna(), None)
    r = TestClient(app).post(f"/models/{mid}/predict", json={"rows": rows.to_dict("records"), "explain": False})
    assert r.status_code == 200, r.text
    assert any("NEW" in w for w in json.loads(r.headers["X-Input-Warnings"]))
    bad = TestClient(app).post(f"/models/{mid}/predict",
                               json={"rows": [{"row_id": "x", "qty": "lots"}], "explain": False})
    assert bad.status_code == 422 and bad.json()["detail"]["errors"]


def test_cli_exits_nonzero_on_missing_column(split, schema_path, outputs, tmp_path, capsys):
    from src.predict import main

    _, test = split
    mid = _model(split, schema_path)
    test.drop(columns="qty").to_csv(tmp_path / "new.csv", index=False)
    out = tmp_path / "sub.csv"
    assert main(["--model-id", mid, "--input", str(tmp_path / "new.csv"), "--out", str(out)]) != 0
    assert "missing column 'qty'" in capsys.readouterr().err and not out.exists()
    test.to_csv(tmp_path / "ok.csv", index=False)
    assert main(["--model-id", mid, "--input", str(tmp_path / "ok.csv"), "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == len(test) + 1


def test_old_model_without_schema_still_predicts(split, outputs):
    from src.api.main import app

    _, test = split
    mid = _model(split)
    r = TestClient(app).post(f"/models/{mid}/predict/batch", files=_csv(test.drop(columns="qty")))
    assert r.status_code == 200
    assert len(r.text.strip().splitlines()) == len(test) + 1
