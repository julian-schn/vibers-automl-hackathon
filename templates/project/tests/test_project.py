"""Fixed tests shipped with every generated project (not generated per run)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict  # noqa: E402

META = json.loads((ROOT / "model" / "meta.json").read_text())
SAMPLE = ROOT / "tests" / "sample_input.csv"
EXPECTED = ROOT / "tests" / "sample_expected.csv"
ID = META.get("id_column") or "row_id"


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE, low_memory=False)


def test_smoke_cli(tmp_path, sample):
    out = tmp_path / "pred.csv"
    res = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input", str(SAMPLE), "--out", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    assert len(pd.read_csv(out)) == len(sample)


def test_schema_accepts_sample(sample):
    if not (ROOT / "schema.py").exists():
        pytest.skip("no schema.py in this project")
    predict.check(sample)


def test_submission_format(sample):
    out = predict.predict(sample)
    assert list(out.columns) == [ID, META["target"]]
    assert len(out) == len(sample)
    if ID in sample.columns:
        assert out[ID].astype(str).tolist() == sample[ID].astype(str).tolist()
    assert out[META["target"]].notna().all()
    assert set(out[META["target"]].astype(str)) <= {str(c) for c in META["classes"]}


def test_reproducible(sample):
    first, second = predict.predict(sample), predict.predict(sample)
    pd.testing.assert_frame_equal(first, second)
    expected = pd.read_csv(EXPECTED, dtype=str)
    assert first[META["target"]].astype(str).tolist() == expected[META["target"]].tolist()


def test_missing_input_column_is_tolerated(sample):
    drop = next(c for c in META["input_columns"] if c != ID)
    out = predict.predict(sample.drop(columns=[drop]))
    assert len(out) == len(sample)
