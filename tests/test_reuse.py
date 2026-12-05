"""Whole-pipeline reuse tests (docs/pipeline.md, "Tests über die ganze Pipeline", Beschluss #20).

Runs the full workflow offline on data unrelated to the retail case and checks that it completes,
writes a valid submission and beats a majority-class Dummy. Run with `pytest -m reuse`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine, make_classification
from sklearn.metrics import f1_score

pytestmark = pytest.mark.reuse


def synthetic() -> tuple[pd.DataFrame, str]:
    """make_classification plus the messiness real tables have: categoricals, dates, gaps, a constant, imbalance."""
    rng = np.random.default_rng(42)
    X, y = make_classification(n_samples=1500, n_features=6, n_informative=4, n_classes=4,
                               weights=[0.6, 0.25, 0.1, 0.05], random_state=42)
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(6)]).round(4)
    df.insert(0, "record_id", [f"R{i:05d}" for i in range(len(df))])
    df["channel"] = np.where(X[:, 0] > 0, "web", np.where(X[:, 1] > 0, "store", "phone"))
    df["region"] = rng.choice(["north", "south", "east", "west"], len(df))
    start = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 365, len(df)), unit="D")
    df["opened_on"] = start.strftime("%Y-%m-%d")
    df["closed_on"] = (start + pd.to_timedelta(5 + 10 * y + rng.integers(0, 25, len(df)), unit="D")).strftime("%Y-%m-%d")
    df.loc[rng.random(len(df)) < 0.15, "num_5"] = np.nan
    df.loc[rng.random(len(df)) < 0.10, "region"] = None
    df["source_system"] = "ERP"
    df["segment"] = pd.Series(y).map({0: "bronze", 1: "silver", 2: "gold", 3: "platinum"})
    return df, "segment"


def wine() -> tuple[pd.DataFrame, str]:
    df = load_wine(as_frame=True).frame.rename(columns={"target": "cultivar"})
    df["cultivar"] = "cultivar_" + df["cultivar"].astype(str)
    df.insert(0, "sample_id", [f"W{i:04d}" for i in range(len(df))])
    return df, "cultivar"


def run_pipeline(df: pd.DataFrame, target: str, id_col: str):
    from src import store
    from src.orchestrator import Orchestrator, create_run
    from src.schemas.run import RunCreate

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:].drop(columns=[target])
    tr = store.save_dataset(train.to_csv(index=False).encode(), "train.csv")
    te = store.save_dataset(test.to_csv(index=False).encode(), "test.csv")
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                               prompt=f"Predict the {target} for every row.", budget_preset="quick",
                               auto_approve=True))
    run = Orchestrator(run.id).advance()
    sub_path = store.run_dir(run.id) / "submission.csv"
    return run, train, test, sub_path


@pytest.mark.parametrize("make", [synthetic, wine], ids=["synthetic", "wine"])
def test_pipeline_runs_on_unrelated_data(make, outputs, monkeypatch):
    monkeypatch.setenv("AUTOML_NO_LLM", "1")
    df, target = make()
    id_col = df.columns[0]
    run, train, test, sub_path = run_pipeline(df, target, id_col)

    assert run.status == "completed", run.error
    sub = pd.read_csv(sub_path)
    assert list(sub.columns) == [id_col, target]
    assert len(sub) == len(test)
    assert set(sub[id_col]) == set(test[id_col])
    assert sub[target].notna().all()
    assert set(sub[target]) <= set(train[target])

    y = train[target].astype(str)
    dummy = f1_score(y, [y.mode()[0]] * len(y), average="macro")
    assert run.best_metrics["macro_f1"] > dummy
