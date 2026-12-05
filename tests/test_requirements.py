"""Issue #9: requirements agent reads docs + CSV header, model catalog prefilter by hard constraints."""

import pytest

from src.models.catalog import constraints_from_prompt, load_catalog, prefilter
from src.schemas.task_spec import Constraints


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def _names(choices):
    return [m.name for m in choices]


def test_catalog_has_the_portfolio(catalog):
    assert _names(catalog) == ["logreg", "lightgbm", "catboost", "extratrees"]
    for e in catalog:
        assert {e.explainable, e.cpu, e.categorical, e.class_weight, e.proba} <= {True, False}


def test_no_constraints_keeps_everything(catalog):
    keep, drop = prefilter(catalog, Constraints())
    assert _names(keep) == ["logreg", "lightgbm", "catboost", "extratrees"] and drop == []


def test_cpu_only_and_explainable_removes_non_explainable_but_keeps_lightgbm(catalog):
    c = constraints_from_prompt("CPU only, the model must be explainable for the auditors.", catalog)
    assert c.cpu_only and c.explainable_required
    keep, drop = prefilter(catalog, c)
    assert _names(keep) == ["logreg", "lightgbm"]
    assert sorted(_names(drop)) == ["catboost", "extratrees"]
    assert all("explainab" in m.reason for m in drop)
    assert "never removed" in next(m for m in keep if m.name == "lightgbm").reason


def test_german_constraints_and_latency(catalog):
    c = constraints_from_prompt("Das Modell muss erklärbar sein und in Echtzeit Wahrscheinlichkeiten liefern.", catalog)
    assert c.explainable_required and c.fast_inference and c.proba_required


def test_lightgbm_removed_only_when_user_demands_another_model(catalog):
    c = constraints_from_prompt("Please use only CatBoost for this.", catalog)
    assert c.requested_models == ["catboost"]
    keep, drop = prefilter(catalog, c)
    assert _names(keep) == ["catboost"]
    assert "lightgbm" in _names(drop)
    # a plain mention is not a demand
    assert constraints_from_prompt("CatBoost might be nice to compare.", catalog).requested_models == []


def test_never_empty(catalog):
    keep, _ = prefilter(catalog, Constraints(requested_models=["does_not_exist"]))
    assert "lightgbm" in _names(keep)


class CaptureLLM:
    """Records what would be sent to the provider and answers like a model would."""

    model, max_tokens = "fake-model", 1500

    def __init__(self):
        self.transcript, self.users = [], []

    def chat_json(self, system, user, schema, meter=None):
        self.users.append(user)
        return schema(task_type="classification", target="label", id_column="row_id")


def _run_agent(tiny_df, monkeypatch, docs=None, prompt="predict the label"):
    import src.agents.base as base
    from src.agents.base import AgentContext
    from src.agents.requirements import propose_task_spec

    llm = CaptureLLM()
    monkeypatch.setattr(base, "get_llm", lambda agent: llm)
    spec = propose_task_spec(prompt, list(tiny_df.columns), tiny_df.nunique().to_dict(), len(tiny_df),
                             AgentContext(), docs=docs)
    return spec, llm.users[0]


def test_llm_payload_has_column_names_but_no_cell_values(tiny_df, outputs, monkeypatch):
    spec, payload = _run_agent(tiny_df, monkeypatch)
    assert spec.source == "llm" and spec.candidate_models
    for col in tiny_df.columns:
        assert col in payload
    values = {str(v) for c in tiny_df.columns if c != "label" for v in tiny_df[c].dropna().unique()[:20]}
    leaked = [v for v in values if len(v) > 2 and v in payload]
    assert leaked == []


def test_docs_reach_the_prompt_clipped(tiny_df, outputs, monkeypatch):
    from src.agents.requirements import DOC_CLIP_CHARS

    brief = "BRIEF-START " + "x" * (DOC_CLIP_CHARS * 2)
    _, payload = _run_agent(tiny_df, monkeypatch, docs={"problem_brief.md": brief, "dict.md": "DICT-MARK"})
    assert "### problem_brief.md" in payload and "BRIEF-START" in payload and "DICT-MARK" in payload
    assert "x" * (DOC_CLIP_CHARS + 1) not in payload and "[clipped" in payload


def test_old_business_override_still_applies(outputs, monkeypatch):
    import yaml

    from src.llm.registry import agent_config, describe_agents

    path = outputs / "configs" / "agents.local.yaml"
    path.write_text(yaml.safe_dump({"agents": {"business": {"model": "old-name-model"}}}))
    assert agent_config("requirements")["model"] == "old-name-model"
    path.write_text(yaml.safe_dump({"agents": {"business": {"model": "old"}, "requirements": {"model": "new"}}}))
    assert agent_config("requirements")["model"] == "new" and agent_config("business")["model"] == "new"
    assert "requirements" in [a["agent"] for a in describe_agents()]


def test_run_reads_default_docs_and_task_spec_has_candidates(tiny_df, outputs):
    from src import store
    from src.orchestrator import Orchestrator, create_run
    from src.schemas.run import RunCreate

    tr = store.save_dataset(tiny_df.to_csv(index=False).encode(), "train.csv")
    run = create_run(RunCreate(dataset_id=tr["dataset_id"], prompt="predict the label"))
    docs = store.read_json(store.run_dir(run.id) / "docs.json")
    assert set(docs) == {"README.md", "problem_brief.md", "data_dictionary.md"}
    run = Orchestrator(run.id).advance()
    assert run.status == "awaiting_approval"  # G1 complete -> waits for the user
    spec = store.read_yaml(store.run_dir(run.id) / "task_spec.yaml")
    assert [m["name"] for m in spec["candidate_models"]][:2] == ["logreg", "lightgbm"]
    assert spec["budget"]["max_minutes"] > 0
