"""Validator v2a (#30): FPR, recomputed metrics, error analysis, robustness in Phase 5."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.fpr import fpr


def test_fpr_matches_hand_computed_example():
    # true:  a a a b b c      pred: a b a b a c
    # a: FP = 1 (a b-row predicted a), TN = 2 (b-row as b, c-row as c) -> 1/3
    # b: FP = 1 (an a-row predicted b), TN = 3 (a,a,c rows not b)       -> 1/4
    # c: FP = 0, TN = 5                                                -> 0
    r = fpr(list("aaabbc"), list("abab" "ac"), ["a", "b", "c"])
    assert r["per_class"] == {"a": pytest.approx(1 / 3, abs=1e-6), "b": pytest.approx(0.25), "c": 0.0}
    assert r["macro"] == pytest.approx((1 / 3 + 0.25 + 0) / 3, abs=1e-6)


def test_fpr_perfect_and_unseen_class():
    r = fpr(["x", "y"], ["x", "y"], ["x", "y", "z"])
    assert r["per_class"] == {"x": 0.0, "y": 0.0, "z": 0.0}
    assert r["macro"] == 0.0


def test_recompute_matches_phase4_and_finds_weakest_class():
    from src.agents.base import AgentContext
    from src.agents.validator import recompute
    from src.evaluation.score import score

    labels = ["a", "b", "c"]
    y = pd.Series(list("aaaabbbcc"))
    proba = np.array([[.9, .05, .05]] * 4 + [[.1, .8, .1]] * 2 + [[.6, .3, .1]] + [[.1, .1, .8], [.2, .7, .1]])
    reported = score(y, np.array(labels)[proba.argmax(1)])["metrics"]
    ctx = AgentContext()
    out = recompute(y, proba, labels, None, reported, {"macro_f1": 0.5}, [0.8, 0.9], ctx)
    assert out["recomputed"]["matches"]
    assert out["weakest_classes"][0]["label"] in {"b", "c"}
    assert out["fold_spread"] == {"mean": 0.85, "std": 0.05, "min": 0.8, "max": 0.9}
    assert out["baseline_gap"]["macro_f1"] == pytest.approx(reported["macro_f1"] - 0.5, abs=1e-6)
    # class weights change the labels: a huge weight on c turns every row into c
    heavy = recompute(y, proba, labels, {"c": 100.0}, reported, {}, [], ctx)
    assert not heavy["recomputed"]["matches"]
    assert heavy["fpr"]["per_class"]["c"] == 1.0


@pytest.fixture
def full_run(tiny_df, outputs, monkeypatch, tmp_path):
    from src.config import ROOT, get_settings
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    cfg["presets"]["quick"].update(robustness_check=True)
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("AUTOML_BASE_CONFIG", str(path))
    monkeypatch.setenv("AUTOML_NO_LLM", "1")
    get_settings.cache_clear()
    from src import store
    from src.orchestrator import Orchestrator, create_run
    from src.schemas.run import RunCreate
    tr = store.save_dataset(tiny_df.to_csv(index=False).encode(), "train.csv")
    te = store.save_dataset(tiny_df.drop(columns=["label"]).to_csv(index=False).encode(), "test.csv")
    r = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                             prompt="predict the label", budget_preset="quick", auto_approve=True))
    return Orchestrator(r.id).advance()


def test_run_writes_fpr_report_and_robustness_from_validator(full_run):
    from src import store
    assert full_run.status == "completed", full_run.error
    d = store.run_dir(full_run.id)
    rep = json.loads((d / "cv_report.json").read_text())
    assert set(rep["fpr"]["per_class"]) == set(rep["labels"])
    assert rep["recomputed"]["matches"]
    assert len(rep["weakest_classes"]) == 3
    assert rep["robustness"]["group_column"] == "batch_wave"
    md = (d / "evaluation_report.md").read_text()
    assert "Macro FPR" in md and "Weakest classes" in md
    robust = [e for e in store.read_events(full_run.id)
              if e.type == "decision" and e.data["title"] == "Robustness check on grouped folds"]
    assert robust and robust[0].data["agent"] == "validator"
    assert robust[0].phase == "evaluation"
