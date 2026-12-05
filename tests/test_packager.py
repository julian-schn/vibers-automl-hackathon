"""Project packager (#35): the generated project runs on its own and matches src/predict.py."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def packaged(tmp_path_factory):
    import numpy as np
    from src.config import get_settings

    tmp = tmp_path_factory.mktemp("pkg")
    mp = pytest.MonkeyPatch()
    mp.setenv("AUTOML_OUTPUTS_DIR", str(tmp))
    mp.setenv("AUTOML_NO_LLM", "1")
    get_settings.cache_clear()
    rng = np.random.default_rng(42)
    n = 400
    label = rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1])
    df = pd.DataFrame({
        "row_id": [f"R{i:05d}" for i in range(n)],
        "qty": np.where(label == "A", 10, np.where(label == "B", 50, 90)) + rng.normal(0, 3, n).round(1),
        "channel": rng.choice(["web", "store"], size=n),
        "opened": (pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")).strftime("%Y-%m-%d"),
        "label": label,
    })
    from src import store
    from src.orchestrator import Orchestrator, create_run
    from src.schemas.run import RunCreate
    tr = store.save_dataset(df.to_csv(index=False).encode(), "train.csv")
    te = store.save_dataset(df.drop(columns=["label"]).to_csv(index=False).encode(), "test.csv")
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                               prompt="predict the label", budget_preset="quick", auto_approve=True))
    run = Orchestrator(run.id).advance()
    yield run, store.run_dir(run.id), df
    mp.undo()
    get_settings.cache_clear()


def test_project_layout_and_zip(packaged):
    run, d, _ = packaged
    assert run.status == "completed", run.error
    proj = d / "project"
    for f in ("predict.py", "README.md", "requirements.txt", "schema.py", "model/model.joblib", "model/meta.json",
              "tests/test_project.py", "tests/sample_input.csv", "tests/sample_expected.csv",
              "src/features/transforms.py"):
        assert (proj / f).exists(), f
    readme = (proj / "README.md").read_text()
    assert "{{" not in readme and "label" in readme
    reqs = (proj / "requirements.txt").read_text().splitlines()
    names = {r.split("==")[0] for r in reqs}
    assert {"numpy", "pandas", "scikit-learn", "joblib", "pandera", "pytest"} <= names
    assert all("==" in r for r in reqs)
    assert "fastapi" not in names and "openai" not in names  # inference only
    assert not (proj / "src" / "orchestrator.py").exists()
    with zipfile.ZipFile(d / "project.zip") as z:
        assert "predict.py" in z.namelist()


def test_generated_project_tests_pass_on_their_own(packaged):
    _, d, _ = packaged
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                         cwd=d / "project", capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "5 passed" in res.stdout


def test_project_predicts_like_src_predict(packaged, tmp_path):
    run, d, df = packaged
    from src.predict import predict_frame
    rows = df.drop(columns=["label"]).sample(100, random_state=1)
    rows.to_csv(tmp_path / "in.csv", index=False)
    res = subprocess.run([sys.executable, "predict.py", "--input", str(tmp_path / "in.csv"),
                          "--out", str(tmp_path / "out.csv")], cwd=d / "project", capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    ours = pd.read_csv(tmp_path / "out.csv", dtype=str)
    ref = predict_frame(run.model_id, rows).astype(str)
    assert ours["label"].tolist() == ref["label"].tolist()
    assert json.loads((d / "project" / "model" / "meta.json").read_text())["target"] == "label"
