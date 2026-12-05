"""Issue #31: leakage audit, success criterion, Go / No-Go and at most one rollback."""

import json

import numpy as np
import pytest

from src.agents.base import AgentContext
from src.schemas.decision import Criterion, LeakageAudit, LeakageFinding
from src.schemas.task_spec import TaskSpec

PLAN = {"drop": ["row_id"], "date_columns": ["start_date", "end_date"], "date_intervals": True,
        "missing_flags": True, "equality_flags": True, "frequency_encoding": True, "extra": []}


def _xy(df):
    folds = np.arange(len(df)) % 5
    return df.drop(columns=["label"]), df["label"], folds


def test_audit_flags_planted_target_copy(tiny_df, outputs):
    from src.evaluation.leakage_audit import audit_leakage

    df = tiny_df.copy()
    df["leak_code"] = df["label"].map({"A": 0, "B": 1, "C": 2})  # numeric re-encoding passes G3's string check
    X, y, folds = _xy(df)
    audit = audit_leakage(X, y, folds, PLAN, None, AgentContext())
    assert audit.fixed_checks and all(audit.fixed_checks.values())  # G3 alone would not catch it
    assert audit.hard_failure
    hard = [f for f in audit.findings if f.severity == "hard"]
    assert [f.feature for f in hard] == ["leak_code"] and hard[0].source == "single_feature"
    assert audit.signals[0].feature == "leak_code" and audit.signals[0].oof_accuracy == 1.0
    assert audit.review_source == "fallback"


def test_audit_clean_data_has_no_hard_finding(tiny_df, outputs):
    from src.evaluation.leakage_audit import audit_leakage

    X, y, folds = _xy(tiny_df)
    audit = audit_leakage(X, y, folds, PLAN, None, AgentContext())
    assert not audit.hard_failure
    assert "row_id" not in {s.feature for s in audit.signals}  # dropped by the plan, not audited


def test_llm_review_findings_are_suspect_only(tiny_df, outputs, monkeypatch):
    import src.agents.base as base
    from src.evaluation.leakage_audit import audit_leakage
    from src.schemas.decision import LeakageReview

    class FakeLLM:
        model, max_tokens, transcript = "fake", 100, []

        def chat_json(self, system, user, schema, meter=None):
            assert "category" in user and schema is LeakageReview
            return LeakageReview(suspects=[{"feature": "category", "reason": "looks post-outcome"},
                                           {"feature": "invented", "reason": "not a feature"}])

    monkeypatch.setattr(base, "get_llm", lambda agent: FakeLLM())
    X, y, folds = _xy(tiny_df)
    fs = {"features": [{"feature": "category", "origin": "category"}, {"feature": "qty", "origin": "qty"}]}
    audit = audit_leakage(X, y, folds, PLAN, fs, AgentContext())
    llm = [f for f in audit.findings if f.source == "llm_review"]
    assert audit.review_source == "llm"
    assert [(f.feature, f.severity) for f in llm] == [("category", "suspect")]
    assert not audit.hard_failure


def _crit(target="met"):
    return [Criterion(name="target_metric", status=target, detail="x"),
            Criterion(name="runtime", status="not_met", detail="y"),
            Criterion(name="tokens", status="met", detail="z")]


def test_success_criteria_met_not_met_not_measured():
    from src.evaluation.decision import success_criteria

    spec = TaskSpec(target="label")
    spec.budget.max_minutes, spec.budget.max_tokens = 1, 100
    c = {x.name: x.status for x in success_criteria(
        {"metrics": {"macro_f1": 0.5}, "baseline": {"macro_f1": 0.4}}, spec, 120.0, 50)}
    assert c == {"target_metric": "met", "runtime": "not_met", "tokens": "met"}
    c = {x.name: x.status for x in success_criteria({"metrics": {"macro_f1": 0.3}}, spec, None, None)}
    assert c == {"target_metric": "not_measured", "runtime": "not_measured", "tokens": "not_measured"}
    c = {x.name: x.status for x in success_criteria(
        {"metrics": {"macro_f1": 0.3}, "baseline": {"macro_f1": 0.4}}, spec, 1.0, 1)}
    assert c["target_metric"] == "not_met"


def test_decision_rules():
    from src.evaluation.decision import decide_go

    clean = LeakageAudit()
    leak = LeakageAudit(hard_failure=True, findings=[
        LeakageFinding(source="single_feature", feature="leak_code", severity="hard", detail="copy")])
    ok = {"target_not_in_features": True, "transforms_fit_in_fold": True}

    go = decide_go(clean, _crit(), ok, 0, {})
    assert (go.verdict, go.action, go.rollback_phase) == ("go", "deploy", None)
    assert "over budget" in go.reason  # runtime missed: reported, not blocking

    d = decide_go(leak, _crit(), ok, 0, {})
    assert (d.verdict, d.action, d.rollback_phase, d.drop_features) == ("no_go", "rollback", "data_preparation",
                                                                         ["leak_code"])
    d = decide_go(clean, _crit("not_met"), ok, 0, {})
    assert (d.action, d.rollback_phase) == ("rollback", "modeling")
    d = decide_go(clean, _crit(), {**ok, "target_not_in_features": False}, 0, {})
    assert d.rollback_phase == "data_preparation"
    d = decide_go(leak, _crit(), ok, 1, {})
    assert (d.verdict, d.action, d.rollback_phase) == ("no_go", "ship_best_so_far", None)
    assert decide_go(clean, _crit("not_measured"), ok, 0, {}).verdict == "go"


def test_context_reads_issue30_fields_defensively():
    from src.evaluation.decision import report_context

    assert report_context({}) == {"fpr_macro": None, "fold_spread": None, "weakest_classes": None,
                                  "baseline_gap": None, "robustness_macro_f1": None}
    ctx = report_context({"fpr": {"per_class": {}, "macro": 0.03}, "robustness": {"metrics": {"macro_f1": 0.5}},
                          "fold_spread": {"macro_f1": 0.01}, "weakest_classes": ["A"], "baseline_gap": 0.1})
    assert ctx["fpr_macro"] == 0.03 and ctx["robustness_macro_f1"] == 0.5 and ctx["weakest_classes"] == ["A"]
    assert report_context({"fpr": "weird", "robustness": None})["fpr_macro"] is None


@pytest.fixture
def pipeline(outputs, monkeypatch):
    """Whole pipeline (auto-approve, no LLM); returns a function(df) -> finished Run."""
    monkeypatch.setenv("AUTOML_NO_LLM", "1")

    def run(df):
        from src import store
        from src.orchestrator import Orchestrator, create_run
        from src.schemas.run import RunCreate

        tr = store.save_dataset(df.to_csv(index=False).encode(), "train.csv")
        te = store.save_dataset(df.drop(columns=["label"]).to_csv(index=False).encode(), "test.csv")
        r = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                                 prompt="predict the label", budget_preset="quick", auto_approve=True))
        return Orchestrator(r.id).advance()

    return run


def _validator_titles(run_id):
    from src import store
    return [e.data["title"] for e in store.read_events(run_id)
            if e.type == "decision" and e.data["agent"] == "validator"]


def test_forced_no_go_rolls_back_once_then_deploys(pipeline, tiny_df, monkeypatch):
    import src.orchestrator as orch
    from src import store
    from src.evaluation.decision import decide_go

    seen: list[int] = []

    def always_below_baseline(audit, criteria, checks, rollbacks_used, cv=None):
        seen.append(rollbacks_used)
        return decide_go(audit, _crit("not_met"), checks, rollbacks_used, cv)

    monkeypatch.setattr(orch, "decide_go", always_below_baseline)
    run = pipeline(tiny_df)
    assert run.status == "completed", run.error
    assert run.rollbacks == 1 and seen == [0, 1]  # evaluation ran twice, rolled back exactly once
    assert run.model_id and (store.run_dir(run.id) / "submission.csv").exists()
    d = json.loads((store.run_dir(run.id) / "decision.json").read_text())
    assert (d["verdict"], d["action"]) == ("no_go", "ship_best_so_far")
    assert json.loads((store.run_dir(run.id) / "rollback.json").read_text())["to_phase"] == "modeling"
    g5 = next(g for g in run.gates if g.id == "G5")
    assert g5.status == "failed" and "shipping the best model so far" in g5.reason
    assert _validator_titles(run.id).count("Go / No-Go") == 2


def test_planted_leak_rolls_back_to_preparation_and_drops_it(pipeline, tiny_df):
    from src import store

    df = tiny_df.copy()
    df["leak_code"] = df["label"].map({"A": 0, "B": 1, "C": 2})
    run = pipeline(df)
    assert run.status == "completed", run.error
    assert run.rollbacks == 1
    rb = json.loads((store.run_dir(run.id) / "rollback.json").read_text())
    assert (rb["to_phase"], rb["drop_features"]) == ("data_preparation", ["leak_code"])
    assert "leak_code" in json.loads((store.run_dir(run.id) / "feature_plan.json").read_text())["drop"]
    d = json.loads((store.run_dir(run.id) / "decision.json").read_text())
    assert d["verdict"] == "go", d["reason"]
    assert next(g for g in run.gates if g.id == "G5").status == "passed"
    assert (store.run_dir(run.id) / "leakage_audit.json").exists()
