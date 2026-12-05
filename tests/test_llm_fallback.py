from src.agents.base import AgentContext
from src.agents.requirements import propose_task_spec
from src.agents.translator import explain
from src.llm.registry import describe_agents, get_llm


def test_no_key_means_fallback(outputs):
    assert get_llm("business") is None
    assert all(a["mode"] == "fallback" for a in describe_agents())


def test_requirements_rules_find_target_and_id(tiny_df, outputs):
    events = []
    ctx = AgentContext(emit=lambda m, d: events.append(d))
    spec = propose_task_spec("we need to predict the label", list(tiny_df.columns),
                             tiny_df.nunique().to_dict(), len(tiny_df), ctx)
    assert spec.target == "label" and spec.id_column == "row_id" and spec.task_type == "classification"
    assert spec.source == "rules"
    assert events[0]["llm"] == "fallback"


def test_translator_template(outputs):
    text = explain("A", 0.9, ("B", 0.05), [("qty", 3)], AgentContext())
    assert text.startswith("Predicted A with 90% confidence") and "qty=3" in text


def test_decision_attaches_llm_exchange(tiny_df, outputs, monkeypatch):
    """When an agent's LLM answers, its prompt/response show up in that agent's decision."""
    import src.agents.base as base

    class FakeLLM:
        model = "fake-model"

        def __init__(self):
            self.transcript = []

        def chat_json(self, system, user, schema, meter=None):
            self.transcript.append({"model": self.model, "system": system, "user": user,
                                    "response": '{"task_type":"classification","target":"label"}', "tokens": 42})
            return schema(task_type="classification", target="label", id_column="row_id")

    monkeypatch.setattr(base, "get_llm", lambda agent: FakeLLM())
    decisions = []
    ctx = AgentContext(on_decision=decisions.append)
    spec = propose_task_spec("predict it", list(tiny_df.columns), tiny_df.nunique().to_dict(), len(tiny_df), ctx)
    assert spec.source == "llm"
    d = next(x for x in decisions if x.title.startswith("Derive task spec"))
    assert d.agent == "requirements" and d.source == "llm"
    assert d.llm[0].model == "fake-model" and d.llm[0].tokens == 42
    assert any("LLM reviewed" in r for r in d.rationale)
