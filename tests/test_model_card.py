"""Model card (#34): renders with and without #30/#31 fields, LLM writes only summary + limits."""

import json

import pytest
import yaml

from src import store
from src.agents.base import AgentContext
from src.deploy.model_card import NM, CardText, write_model_card
from src.llm.client import TokenMeter

PER_CLASS = {"A": {"f1": 0.9, "recall": 0.92, "precision": 0.88, "support": 400},
             "B": {"f1": 0.7, "recall": 0.65, "precision": 0.75, "support": 180},
             "C": {"f1": 0.4, "recall": 0.35, "precision": 0.5, "support": 20}}
METRICS = {"macro_f1": 0.6667, "balanced_accuracy": 0.64, "weighted_f1": 0.82}
BASE = {"macro_f1": 0.55, "balanced_accuracy": 0.54, "weighted_f1": 0.75}


def _run_dir(root, full: bool):
    d = root / "runs" / "run_test"
    d.mkdir(parents=True)
    (d / "task_spec.yaml").write_text(yaml.safe_dump({"target": "label", "id_column": "row_id",
                                                      "budget": {"preset": "quick", "max_minutes": 5}}))
    best = {"model": "ensemble", "variant": "tree+linear", "params": {},
            "members": [{"model": "lightgbm", "variant": "tree", "macro_f1": 0.65},
                        {"model": "logreg", "variant": "linear", "macro_f1": 0.6}],
            "class_weights": {"A": 1.0, "B": 1.2, "C": 2.0}, "fold_macro_f1": [0.66, 0.67, 0.67],
            "metrics": METRICS, "baselines": {"decision_tree": BASE}}
    cv = {"metrics": METRICS, "per_class": PER_CLASS, "labels": ["A", "B", "C"], "baseline": BASE,
          "confusion_matrix": []}
    run = {"phase_timings": {"business_understanding": 1.2, "modeling": 30.5},
           "tokens_by_phase": {"business_understanding": {"requirements": {"prompt": 1000, "completion": 200}}}}
    if full:  # #30 + #31 fields
        cv.update({"fpr": {"per_class": {"A": 0.1, "B": 0.05, "C": 0.01}, "macro": 0.0533},
                   "fold_spread": {"mean": 0.6667, "std": 0.005, "min": 0.66, "max": 0.67},
                   "weakest_classes": [{"label": "C", "f1": 0.4, "recall": 0.35, "fpr": 0.01, "support": 20}],
                   "baseline_gap": {"macro_f1": 0.1167}, "robustness": {"group_column": "wave", "n_splits": 3,
                                                                       "metrics": {"macro_f1": 0.55}}})
        (d / "decision.json").write_text(json.dumps({
            "verdict": "go", "action": "deploy", "reason": "beats the baseline, no leakage",
            "criteria": [{"name": "target_metric", "status": "met", "detail": "0.6667 >= 0.55"}]}))
    (d / "best_model.json").write_text(json.dumps(best))
    (d / "cv_report.json").write_text(json.dumps(cv))
    (d / store.RUN_STATE).write_text(json.dumps(run))
    return d


def _no_llm(monkeypatch):
    import src.agents.base as base
    monkeypatch.setenv("AUTOML_NO_LLM", "1")
    calls = []
    real = base.get_llm
    monkeypatch.setattr(base, "get_llm", lambda agent: calls.append(agent) or real(agent))
    return calls


def test_card_renders_with_30_31_fields(outputs, monkeypatch):
    _no_llm(monkeypatch)
    d = _run_dir(outputs, full=True)
    out = write_model_card(d, "mdl_x", AgentContext())
    card = out.read_text()
    assert out == d / "model_card.md"
    assert (store.model_dir("mdl_x") / "model_card.md").read_text() == card
    for s in ["0.6667", "0.0533", "+0.1167", "lightgbm", "logreg", "C 2.00", "GO", "beats the baseline",
              "drop +0.1167", "`wave`", "30.5 s", "requirements", "no price configured", "python -m src.predict",
              "Classes with fewer than 30 training rows: C (20)"]:
        assert s in card, s
    assert "Macro FPR" in card and f"Fold spread: {NM}" not in card


def test_card_renders_without_30_31_fields(outputs, monkeypatch):
    _no_llm(monkeypatch)
    d = _run_dir(outputs, full=False)
    card = write_model_card(d, "mdl_y", AgentContext()).read_text()
    assert f"- {NM}" in card                                    # fpr + decision
    assert f"Robustness check (grouped CV): {NM}" in card
    assert "No Go / No-Go decision was recorded" in card
    assert "0.6600, 0.6700" in card                             # falls back to best_model fold scores
    assert "| C | 0.4000" in card                               # weakest from per_class


def test_card_survives_an_empty_run_dir(outputs, monkeypatch):
    _no_llm(monkeypatch)
    d = outputs / "runs" / "empty"
    d.mkdir(parents=True)
    (d / "cv_report.json").write_text("{not json")
    card = write_model_card(d, None, None).read_text()
    assert card.count(NM) >= 5 and "No cross-validation report" in card


def test_no_llm_call_under_automl_no_llm(outputs, monkeypatch):
    import src.llm.client as client
    calls = _no_llm(monkeypatch)
    monkeypatch.setattr(client.OpenAICompatClient, "chat", lambda *a, **k: pytest.fail("LLM called"))
    decisions = []
    write_model_card(_run_dir(outputs, full=True), "mdl_z", AgentContext(on_decision=decisions.append))
    assert calls == ["model_card"]                              # asked, got None, no client built
    d = next(x for x in decisions if x.agent == "model_card")
    assert d.source == "rules" and not d.llm


def test_price_fields_give_a_cost_estimate(outputs, monkeypatch):
    _no_llm(monkeypatch)
    import os
    cfg_path = os.environ["AUTOML_AGENTS_CONFIG"]
    cfg = yaml.safe_load(open(cfg_path))
    cfg["agents"]["requirements"] = {"price_input_per_mtok": 1.0, "price_output_per_mtok": 5.0}
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    card = write_model_card(_run_dir(outputs, full=True), "mdl_p", AgentContext()).read_text()
    assert "| requirements | 1,000 | 200 | 1,200 | 0.0020 |" in card    # 1000*1 + 200*5 per 1M
    assert "Estimated cost: 0.0020 USD" in card


def test_fake_llm_writes_summary_and_limits_only(outputs, monkeypatch):
    import src.agents.base as base

    class FakeLLM:
        model, max_tokens = "fake-model", 0

        def __init__(self):
            self.transcript = []

        def chat_json(self, system, user, schema, meter=None):
            facts = json.loads(user)
            assert schema is CardText and facts["metrics"]["macro_f1"] == 0.6667 and "row_id" not in user
            self.transcript.append({"model": self.model, "system": system, "user": user, "response": "{}",
                                    "tokens": 1})
            return CardText(summary="LLM SUMMARY one. Two. Three.", limits=["LLM LIMIT rare class C", "- LLM LIMIT 2"])

    monkeypatch.setattr(base, "get_llm", lambda agent: FakeLLM() if agent == "model_card" else None)
    decisions = []
    ctx = AgentContext(meter=TokenMeter(), on_decision=decisions.append)
    card = write_model_card(_run_dir(outputs, full=True), "mdl_l", ctx).read_text()
    summary = card.split("## Summary")[1].split("## Task")[0]
    limits = card.split("## Limits")[1].split("## How to predict")[0]
    assert summary.strip() == "LLM SUMMARY one. Two. Three."
    assert limits.strip() == "- LLM LIMIT rare class C\n- LLM LIMIT 2"
    assert "Assumes new data" not in card and "This model (" not in card     # template text replaced
    assert "0.6667" in card and "beats the baseline" in card                  # numbers still from the template
    assert "summary and limits by the model_card LLM agent" in card
    d = next(x for x in decisions if x.agent == "model_card")
    assert d.source == "llm" and d.llm[0].model == "fake-model"
