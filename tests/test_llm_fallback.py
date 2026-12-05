from src.agents.base import AgentContext
from src.agents.business import propose_task_spec
from src.agents.translator import explain
from src.llm.registry import describe_agents, get_llm


def test_no_key_means_fallback(outputs):
    assert get_llm("business") is None
    assert all(a["mode"] == "fallback" for a in describe_agents())


def test_business_rules_find_target_and_id(tiny_df, outputs):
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
