from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import store
from src.agents.run_summary import summarize_run


def test_summary_uses_measured_results_and_caches_one_call(outputs):
    run = SimpleNamespace(id="run_summary", model_id="mdl_test")
    store.write_json(store.run_dir(run.id) / "cv_report.json", {
        "metrics": {"macro_f1": .9756},
        "labels": ["A", "B"],
        "robustness": {"metrics": {"macro_f1": .56}},
        "raw_rows": "these records should never go into the provider prompt",
    })
    store.write_json(store.model_dir(run.model_id) / "meta.json",
                     {"target": "label", "model_name": "lightgbm"})
    llm = Mock(model="test/model", transcript=[{"tokens": 91}])
    llm.chat.return_value = "Your model is ready."
    with patch("src.agents.run_summary.get_llm", return_value=llm):
        assert summarize_run(run).model_dump() == {
            "source": "llm", "text": "Your model is ready.", "model": "test/model", "tokens": 91,
        }
        assert summarize_run(run).tokens == 91
    llm.chat.assert_called_once()
    prompt = llm.chat.call_args.args[1]
    assert "0.976" in prompt and "0.56" in prompt
    assert "raw_rows" not in prompt
