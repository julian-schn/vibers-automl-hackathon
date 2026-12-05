"""Phase 4 steps 1-4 (#15): baselines, catalog -> estimator, screening order, top 2, G4 >=, deployment."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.agents.base import AgentContext
from src.agents.experimenter import run_experiments
from src.models.catalog import load_catalog
from src.models.portfolio import (NativeCategorical, build_estimator, default_params, plan_candidates,
                                  screening_order, top_k, variant_for)
from src.models.train_cv import CVResult, fit_full, train_cv
from src.orchestrator import _drivers
from src.schemas.experiment import Experiment

QUICK = {"n_estimators": 20, "catboost_iterations": 20}


def _folds(y, k=3):
    f = np.empty(len(y), dtype=int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        f[va] = i
    return f


def _wine():
    d = load_wine(as_frame=True)
    return d.data, d.target.map(lambda k: f"cultivar_{k}")


def _res(model, f1):
    return CVResult(params={}, oof_proba=np.zeros((1, 1)), oof_pred=np.array([]), classes=[],
                    metrics={"macro_f1": f1}, per_class={}, fold_macro_f1=[], seconds=0, model=model)


def test_screening_order_cheap_to_expensive():
    entries, unknown = screening_order(["catboost", "extratrees", "lightgbm", "svm", "logreg"])
    assert [e.name for e in entries] == ["logreg", "lightgbm", "extratrees", "catboost"]
    assert unknown == ["svm"]


def test_catalog_to_estimator_and_variant():
    cat = {e.name: e for e in load_catalog()}
    assert isinstance(build_estimator("logreg", default_params("logreg", QUICK)), LogisticRegression)
    assert isinstance(build_estimator("lightgbm", default_params("lightgbm", QUICK)), lgb.LGBMClassifier)
    assert isinstance(build_estimator("extratrees", default_params("extratrees", QUICK)), ExtraTreesClassifier)
    cb = build_estimator("catboost", default_params("catboost", QUICK))
    assert isinstance(cb, NativeCategorical) and type(cb.estimator).__name__ == "CatBoostClassifier"
    assert [variant_for(cat[n]) for n in ("logreg", "lightgbm", "catboost", "extratrees")] == \
        ["linear", "tree", "tree", "linear"]
    with pytest.raises(KeyError):
        build_estimator("svm")


def test_rare_class_defaults():
    lgbm = default_params("lightgbm", QUICK)
    assert lgbm["class_weight"] == "balanced" and lgbm["min_child_samples"] == 5 and lgbm["max_delta_step"] > 0
    assert lgbm["n_estimators"] == 20
    assert default_params("logreg", QUICK)["class_weight"] == "balanced"
    assert default_params("extratrees", QUICK)["class_weight"] == "balanced"
    assert default_params("catboost", QUICK)["auto_class_weights"] == "SqrtBalanced"
    assert default_params("catboost", QUICK)["iterations"] == 20


def test_top2_selection_ties_go_to_cheaper():
    rs = [_res("logreg", 0.80), _res("lightgbm", 0.95), _res("extratrees", 0.80), _res("catboost", 0.90)]
    assert [r.model for r in top_k(rs)] == ["lightgbm", "catboost"]
    assert [r.model for r in top_k(rs, 3)] == ["lightgbm", "catboost", "logreg"]


def test_catboost_native_categoricals(tiny_df):
    y = tiny_df["label"]
    X = tiny_df.drop(columns=["label", "row_id"])
    feats = {"drop": ["constant"], "date_columns": ["start_date", "end_date"]}
    c = plan_candidates(["catboost"], QUICK)[0][0]
    res = train_cv(X, y, _folds(y), c.params, feats, variant=c.variant, estimator=c.estimator())
    assert np.isfinite(res.oof_proba).all() and res.metrics["macro_f1"] > 0.5


def test_screening_on_wine_logs_baselines_and_candidates():
    X, y = _wine()
    logged: list[Experiment] = []
    decisions = []
    ctx = AgentContext(on_decision=decisions.append)
    s = run_experiments(X, y, _folds(y), {}, QUICK, ctx, logged.append,
                        candidate_models=["extratrees", "lightgbm", "logreg", "catboost"])
    assert [e.name for e in logged] == ["baseline_dummy", "baseline_decision_tree",
                                       "logreg", "lightgbm", "extratrees", "catboost"]
    assert [e.id for e in logged] == list(range(1, 7))
    cands = [e for e in logged if e.kind == "candidate"]
    assert all(len(e.fold_macro_f1) == 3 and e.tokens == 0 and e.variant in ("tree", "linear") for e in cands)
    dummy = logged[0].macro_f1
    assert all(e.macro_f1 >= dummy or e.comment for e in cands)  # below Dummy only with a logged reason
    assert len(s.top) == 2 and s.best is s.top[0]
    assert s.best.metrics["macro_f1"] == max(e.macro_f1 for e in cands)
    assert {"Baselines on the same folds", "Plan candidate screening"} <= {d.title for d in decisions}
    assert any(d.title.startswith("Screening result") for d in decisions)
    # experiments.jsonl round trip; an old line without the new fields still loads
    assert Experiment.model_validate_json(cands[0].model_dump_json()) == cands[0]
    old = {"id": 1, "name": "lgbm_balanced", "params": {}, "macro_f1": 0.9, "balanced_accuracy": 0.9,
           "weighted_f1": 0.9, "fold_macro_f1_std": 0.01, "seconds": 1.0, "kept": True}
    assert Experiment.model_validate(old).model is None


def test_failed_candidate_is_skipped(monkeypatch):
    import src.models.portfolio as pf

    real = pf.build_estimator

    def broken(entry, params=None):
        if getattr(entry, "name", entry) == "extratrees":
            raise ImportError("not installed")
        return real(entry, params)

    monkeypatch.setattr(pf, "build_estimator", broken)
    X, y = _wine()
    logged: list[Experiment] = []
    s = run_experiments(X, y, _folds(y), {}, QUICK, AgentContext(), logged.append,
                        candidate_models=["logreg", "extratrees"])
    assert [e.name for e in logged if e.kind == "candidate"] == ["logreg"]
    assert s.best.model == "logreg"


def test_deploy_non_lightgbm_winner_and_drivers():
    X, y = _wine()
    for name in ("logreg", "extratrees", "catboost"):
        c = plan_candidates([name], QUICK)[0][0]
        model = fit_full(X, y, c.params, {}, variant=c.variant, estimator=build_estimator(name, c.params))
        assert set(model.predict(X)) <= set(y)
        drivers = _drivers(model)
        assert drivers and set(drivers) <= set(X.columns), (name, drivers)


def test_slow_model_skipped_when_budget_is_half_used():
    X, y = _wine()
    logged: list[Experiment] = []
    decisions = []
    ctx = AgentContext(on_decision=decisions.append, max_seconds=100, elapsed=lambda: 60)
    run_experiments(X, y, _folds(y), {}, QUICK, ctx, logged.append, candidate_models=["catboost", "logreg"])
    assert [e.name for e in logged if e.kind == "candidate"] == ["logreg"]
    assert any(d.decision == "skip (time budget)" for d in decisions)


@pytest.mark.parametrize("best,base,passed", [(0.90, 0.90, True), (0.91, 0.90, True), (0.89, 0.90, False)])
def test_g4_is_best_at_least_baseline(best, base, passed, outputs, monkeypatch):
    """G4 passes on a tie (≥), fails softly below; the run still deploys."""
    import src.orchestrator as orch
    from src import store
    from src.agents.experimenter import Screening
    from src.orchestrator import Orchestrator, create_run, _gate
    from src.schemas.run import GateStatus, RunCreate

    monkeypatch.setenv("AUTOML_NO_LLM", "1")
    X, y = _wine()
    df = pd.concat([X, y.rename("cultivar")], axis=1)
    df.insert(0, "sample_id", [f"W{i:04d}" for i in range(len(df))])
    tr = store.save_dataset(df.to_csv(index=False).encode(), "train.csv")
    real, real_select = orch.run_experiments, orch.tune_and_select

    def fake(*a, **kw):
        s = real(*a, **kw)
        s.baselines["decision_tree"]["metrics"]["macro_f1"] = base
        return Screening(best=s.best, top=s.top, baselines=s.baselines, log=s.log)

    def fake_select(*a, **kw):  # G4 compares the final selection (#16) with the baseline
        sel = real_select(*a, **kw)
        sel.metrics["macro_f1"] = best
        return sel

    monkeypatch.setattr(orch, "run_experiments", fake)
    monkeypatch.setattr(orch, "tune_and_select", fake_select)
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], prompt="Predict the cultivar.",
                               budget_preset="quick", auto_approve=True))
    run = Orchestrator(run.id).advance()
    assert run.status == "completed", run.error
    assert _gate(run, "G4").status == (GateStatus.passed if passed else GateStatus.failed)
    cfg = json.loads((store.run_dir(run.id) / "best_model.json").read_text())
    assert cfg["model"] and cfg["variant"] and len(cfg["top"]) == 2
