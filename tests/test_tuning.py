"""Phase 4 steps 5-7 (#16): deterministic tuning, weight vector, top-2 ensemble, deployment, budget."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.agents.base import AgentContext
from src.agents.experimenter import Screening, run_experiments, split_trials, tune_and_select
from src.models.ensemble import MeanEnsemble
from src.models.portfolio import build_estimator, default_params
from src.models.train_cv import CVResult, build_model
from src.models.tuning import tune
from src.models.weights import confirm_weights, fit_weights, macro_f1, predict_labels, weighted_argmax

QUICK = {"n_estimators": 20, "catboost_iterations": 20}
CLASSES = ["a", "b", "c"]


def _folds(y, k=3):
    f = np.empty(len(y), dtype=int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        f[va] = i
    return f


def _wine():
    d = load_wine(as_frame=True)
    return d.data, d.target.map(lambda k: f"cultivar_{k}")


def _biased(n=900, seed=0):
    """Informative probabilities that under-rate class 'c': a weight on 'c' fixes most of it."""
    rng = np.random.default_rng(seed)
    y = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    p = rng.random((n, 3)) * 0.5
    p[np.arange(n), y] += 0.6
    p[:, 2] *= 0.45
    return p / p.sum(1, keepdims=True), y


def _cv(model, proba, y_idx, folds, seconds=1.0):
    from src.evaluation.score import score
    y = pd.Series(np.array(CLASSES)[y_idx])
    pred = np.array(CLASSES)[proba.argmax(1)]
    m = score(y, pred)
    fold = [score(y[folds == k], pred[folds == k])["metrics"]["macro_f1"] for k in sorted(set(folds))]
    return CVResult(params={}, oof_proba=proba, oof_pred=pred, classes=CLASSES, metrics=m["metrics"],
                    per_class=m["per_class"], fold_macro_f1=fold, seconds=seconds, model=model)


def _screening(*results):
    base = {"metrics": {"macro_f1": 0.0}, "fold_macro_f1": [], "seconds": 0}
    return Screening(best=results[0], top=list(results), baselines={"dummy": base, "decision_tree": base})


# ---------- tuning ----------

def test_tuning_is_deterministic():
    X, y = _wine()
    folds = _folds(y)
    base = default_params("lightgbm", QUICK)
    runs = [tune("lightgbm", "tree", base, X, y, folds, {}, 2, QUICK, seed=42) for _ in range(2)]
    a, b = ([t.metrics["macro_f1"] for t in r.trials] for r in runs)
    assert len(a) == 2 and a == b
    assert [t.params for t in runs[0].trials] == [t.params for t in runs[1].trials]
    assert runs[0].trials[0].params["deterministic"] is True
    assert np.array_equal(runs[0].best.oof_proba, runs[1].best.oof_proba)


def test_tune_and_select_twice_gives_identical_scores():
    X, y = _wine()
    folds = _folds(y)
    preset = {**QUICK, "tune_trials": 2}
    out = []
    for _ in range(2):
        logged = []
        s = run_experiments(X, y, folds, {}, preset, AgentContext(), logged.append,
                            candidate_models=["logreg", "extratrees"])
        sel = tune_and_select(X, y, folds, {}, preset, AgentContext(), s, logged.append)
        out.append((sel.metrics["macro_f1"], [e.macro_f1 for e in logged], sel.weights))
    assert out[0] == out[1]
    kinds = [e.kind for e in logged]
    assert kinds.count("tuning") == 2 and "ensemble" in kinds
    assert all(len(e.fold_macro_f1) == 3 for e in logged if e.kind == "tuning")


def test_split_trials_menu():
    assert split_trials("split_equal", 3, 2) == [2, 1]
    assert split_trials("favor_first", 15, 2) == [10, 5]
    assert split_trials("only_second", 4, 2) == [0, 4]
    assert split_trials("split_equal", 3, 1) == [3]


# ---------- weight vector ----------

def test_macro_f1_matches_sklearn():
    p, y = _biased()
    pred = p.argmax(1)
    assert macro_f1(y, pred, 3) == pytest.approx(f1_score(y, pred, average="macro"))


def test_weight_vector_improves_on_held_out_folds():
    p, y = _biased()
    folds = _folds(y)
    conf = confirm_weights(p, y, folds)
    assert conf["gain"] > 0.02 and conf["heldout"] > conf["before"]
    assert conf["weights"][2] > conf["weights"][0]  # the under-rated class gets the larger weight


def test_weight_vector_rejected_without_held_out_gain():
    rng = np.random.default_rng(1)
    y = rng.choice(3, size=600)
    p = np.eye(3)[y] * 0.9 + 0.05  # already perfect: nothing to gain
    conf = confirm_weights(p, y, _folds(y))
    assert conf["gain"] <= 0
    assert np.array_equal(fit_weights(p, y), np.ones(3))


def test_selection_logs_weight_and_ensemble_decisions_with_before_after():
    p, y = _biased()
    folds = _folds(y)
    decisions = []
    sel = tune_and_select(pd.DataFrame(), pd.Series(np.array(CLASSES)[y]), folds, {}, {"tune_trials": 0},
                          AgentContext(on_decision=decisions.append), _screening(_cv("m1", p, y, folds)),
                          lambda e: None)
    d = next(d for d in decisions if d.title == "Per-class weight vector")
    assert d.decision.startswith("keep") and {"before", "after"} <= set(d.inputs)
    assert sel.weights is not None and sel.class_weights["c"] == sel.weights[2]
    assert sel.metrics["macro_f1"] > _cv("m1", p, y, folds).metrics["macro_f1"]
    assert list(sel.oof_pred) == list(np.array(CLASSES)[weighted_argmax(p, np.array(sel.weights))])


# ---------- ensemble ----------

def _pair(complementary: bool):
    rng = np.random.default_rng(3)
    y = rng.choice(3, size=900)
    folds = _folds(y)
    noise = lambda: rng.random((len(y), 3))  # noqa: E731
    p1, p2 = noise(), noise()
    if complementary:  # each model knows half of the rows; the mean knows all
        half = np.arange(len(y)) % 2 == 0
        p1[half, y[half]] += 1.5
        p2[~half, y[~half]] += 1.5
        p1[~half, y[~half]] += 0.45
    else:  # second model is pure noise
        p1[np.arange(len(y)), y] += 0.7
    p1, p2 = p1 / p1.sum(1, keepdims=True), p2 / p2.sum(1, keepdims=True)
    return y, folds, _cv("m1", p1, y, folds), _cv("m2", p2, y, folds)


@pytest.mark.parametrize("complementary,kept", [(True, True), (False, False)])
def test_ensemble_kept_only_if_better(complementary, kept):
    y, folds, r1, r2 = _pair(complementary)
    first, second = sorted([r1, r2], key=lambda r: -r.metrics["macro_f1"])
    decisions, logged = [], []
    sel = tune_and_select(pd.DataFrame(), pd.Series(np.array(CLASSES)[y]), folds, {}, {"tune_trials": 0},
                          AgentContext(on_decision=decisions.append), _screening(first, second), logged.append)
    d = next(d for d in decisions if d.title == "Ensemble of the top 2")
    assert d.decision.startswith("keep" if kept else "discard") and {"before", "after"} <= set(d.inputs)
    assert sel.is_ensemble is kept
    assert [e.kind for e in logged] == ["ensemble"] and logged[0].kept is kept
    if kept:
        assert d.inputs["after"] > d.inputs["before"]
        assert np.allclose(sel.oof_proba, (r1.oof_proba + r2.oof_proba) / 2)
    else:
        assert sel.members[0].model == first.model


# ---------- budget ----------

def test_budget_overrun_skips_tuning_and_ensemble():
    X, y = _wine()
    folds = _folds(y)
    logged, decisions = [], []
    s = run_experiments(X, y, folds, {}, QUICK, AgentContext(), logged.append,
                        candidate_models=["logreg", "extratrees"])
    n = len(logged)
    ctx = AgentContext(on_decision=decisions.append, max_seconds=1, elapsed=lambda: 5)
    sel = tune_and_select(X, y, folds, {}, {**QUICK, "tune_trials": 4}, ctx, s, logged.append)
    assert len(logged) == n  # no tuning trial, no ensemble line
    titles = [d.title for d in decisions]
    assert "Time budget: skip tuning" in titles and "Time budget: skip ensemble" in titles
    assert sel.members[0] is s.best and not sel.is_ensemble


# ---------- deployment + predict ----------

def test_ensemble_and_weights_in_predict_paths(outputs):
    from src import store
    from src.predict import predict_frame, predict_rows

    X, y = _wine()
    members = [build_model(default_params(n, QUICK), {}, 42, v, build_estimator(n, default_params(n, QUICK)))
               for n, v in (("logreg", "linear"), ("extratrees", "linear"))]
    model = MeanEnsemble(members).fit(X, y)
    import joblib
    weights = {"cultivar_0": 1.0, "cultivar_1": 1.0, "cultivar_2": 1000.0}  # extreme: forces cultivar_2 often
    mdir = store.model_dir("mdl_test_weights")
    mdir.mkdir(parents=True)
    joblib.dump(model, mdir / "model.joblib")
    store.write_json(mdir / "meta.json", {"target": "cultivar", "id_column": None, "drivers": [],
                                          "input_columns": list(X.columns), "class_weights": weights})
    proba = model.predict_proba(X)
    expect = model.classes_[(proba * np.array([1, 1, 1000.0])).argmax(1)]
    assert (expect != model.predict(X)).any()
    assert list(predict_frame("mdl_test_weights", X)["cultivar"]) == list(expect)
    assert list(predict_labels(model, X, weights)) == list(expect)
    rows = X.head(5).to_dict("records")
    resp = predict_rows("mdl_test_weights", rows, explain_=False)
    for i, p in enumerate(resp.predictions):
        assert p.label == expect[i]
        assert p.confidence == round(float(proba[i, list(model.classes_).index(p.label)]), 4)  # unweighted


def test_orchestrator_deploys_ensemble_with_weights(outputs, monkeypatch):
    import src.orchestrator as orch
    from src import store
    from src.orchestrator import Orchestrator, create_run
    from src.predict import predict_frame
    from src.schemas.run import RunCreate

    monkeypatch.setenv("AUTOML_NO_LLM", "1")
    X, y = _wine()
    df = pd.concat([X, y.rename("cultivar")], axis=1)
    df.insert(0, "sample_id", [f"W{i:04d}" for i in range(len(df))])
    tr = store.save_dataset(df.to_csv(index=False).encode(), "train.csv")
    te = store.save_dataset(df.drop(columns=["cultivar"]).to_csv(index=False).encode(), "test.csv")
    real = orch.tune_and_select

    def forced(X_, y_, folds, plan, preset, ctx, screening, on_exp):
        sel = real(X_, y_, folds, plan, {**preset, "tune_trials": 0}, ctx, screening, on_exp)
        sel.members = screening.top[:2]
        sel.weights = [1.0] * (len(sel.classes) - 1) + [1000.0]
        return sel

    monkeypatch.setattr(orch, "tune_and_select", forced)
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                               prompt="Predict the cultivar.", budget_preset="quick", auto_approve=True))
    run = Orchestrator(run.id).advance()
    assert run.status == "completed", run.error
    cfg = json.loads((store.run_dir(run.id) / "best_model.json").read_text())
    assert cfg["model"] == "ensemble" and len(cfg["members"]) == 2 and cfg["class_weights"]
    model, meta = __import__("src.predict", fromlist=["load_model"]).load_model(run.model_id)
    assert isinstance(model, MeanEnsemble) and meta["class_weights"] == cfg["class_weights"]
    sub = pd.read_csv(store.run_dir(run.id) / "submission.csv")
    assert list(sub["cultivar"]) == list(predict_frame(run.model_id, df.drop(columns=["cultivar"]))["cultivar"])
