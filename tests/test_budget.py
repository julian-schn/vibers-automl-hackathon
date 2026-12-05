"""Issue #8: run_state.json, hard time/token budget, tokens + seconds per phase."""

import json

import pytest
import yaml

from src.schemas.run import Phase


class FakeLLM:
    """Counts tokens like a real call, then fails, so every agent falls back to its rules."""

    max_tokens = 1500
    calls: list[str] = []

    def __init__(self, agent):
        self.agent, self.model, self.transcript = agent, "fake-model", []

    def _spend(self, meter):
        FakeLLM.calls.append(self.agent)
        if meter is not None:
            meter.add(self.agent, 100, 20)
        raise RuntimeError("fake provider error")

    def chat(self, system, user, meter=None, json_mode=False):
        self._spend(meter)

    def chat_json(self, system, user, schema, meter=None):
        self._spend(meter)


@pytest.fixture
def budget_run(tiny_df, outputs, monkeypatch, tmp_path):
    """Run the whole pipeline (auto-approve) with a patched preset; returns the finished Run."""
    import src.agents.base as base
    from src.config import ROOT, get_settings

    monkeypatch.setattr(base, "get_llm", lambda agent: FakeLLM(agent))
    FakeLLM.calls = []

    def run(**preset_overrides):
        cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
        cfg["presets"]["quick"].update(preset_overrides)
        path = tmp_path / "base.yaml"
        path.write_text(yaml.safe_dump(cfg))
        monkeypatch.setenv("AUTOML_BASE_CONFIG", str(path))
        get_settings.cache_clear()

        from src import store
        from src.orchestrator import Orchestrator, create_run
        from src.schemas.run import RunCreate

        tr = store.save_dataset(tiny_df.to_csv(index=False).encode(), "train.csv")
        te = store.save_dataset(tiny_df.drop(columns=["label"]).to_csv(index=False).encode(), "test.csv")
        r = create_run(RunCreate(dataset_id=tr["dataset_id"], test_dataset_id=te["dataset_id"],
                                 prompt="predict the label", budget_preset="quick", auto_approve=True))
        return Orchestrator(r.id).advance()

    return run


def _decisions(run_id):
    from src import store
    return [e.data for e in store.read_events(run_id) if e.type == "decision"]


def test_run_state_has_seconds_and_tokens_per_phase(budget_run):
    from src import store

    run = budget_run()
    assert run.status == "completed", run.error
    state = json.loads((store.run_dir(run.id) / "run_state.json").read_text())
    assert not (store.run_dir(run.id) / "run.json").exists()
    assert set(state["phase_timings"]) == {p.value for p in Phase}
    assert all(s >= 0 for s in state["phase_timings"].values())
    # every LLM call is booked on the phase it happened in, split into prompt / completion
    assert FakeLLM.calls and state["tokens_by_phase"]
    for agents in state["tokens_by_phase"].values():
        for t in agents.values():
            assert t["prompt"] > 0 and t["completion"] > 0
    assert state["tokens_by_phase"][Phase.bu.value]["requirements"] == {"prompt": 100, "completion": 20}
    assert sum(state["token_usage"].values()) == 120 * len(FakeLLM.calls)
    assert state["rollbacks"] == 0


def test_token_budget_forces_every_agent_into_fallback(budget_run):
    run = budget_run(max_tokens=1)
    assert run.status == "completed", run.error
    assert FakeLLM.calls == []  # no call was started
    assert run.token_usage == {}
    hits = [d for d in _decisions(run.id) if d["title"].startswith("Token budget")]
    assert hits and all(d["source"] == "rules" and d["agent"] == "orchestrator" for d in hits)


def test_time_budget_stops_experiments_but_still_deploys(budget_run):
    from src import store

    run = budget_run(max_minutes=1e-6)
    assert run.status == "completed", run.error
    assert run.model_id
    lines = [json.loads(x) for x in (store.run_dir(run.id) / "experiments.jsonl").read_text().strip().splitlines()]
    assert [e["kind"] for e in lines] == ["baseline", "baseline", "candidate"]  # first candidate runs, rest skipped
    titles = [d["title"] for d in _decisions(run.id)]
    assert "Time budget: stop experiments" in titles
    assert any(t.startswith("Time budget reached after") for t in titles)
    assert (store.run_dir(run.id) / "submission.csv").exists()


def test_legacy_run_json_still_loads(outputs):
    from src import store
    from src.orchestrator import GATES
    from src.schemas.run import Gate, Run

    run = Run(id="run_legacy", dataset_id="ds_x", prompt="p", budget_preset="quick",
              gates=[Gate(id=g, label=label, human=h) for g, label, h, _ in GATES],
              created_at=store.now(), updated_at=store.now())
    d = store.run_dir(run.id)
    d.mkdir(parents=True)
    (d / "run.json").write_text(run.model_dump_json())
    assert store.load_run("run_legacy").id == "run_legacy"
    assert [r.id for r in store.list_runs()] == ["run_legacy"]


def test_token_meter_by_phase_and_resume():
    from src.llm.client import TokenMeter

    m = TokenMeter()
    m.phase = "modeling"
    m.add("experimenter", 10, 5)
    m.add("experimenter", 1, 1)
    resumed = TokenMeter(m.snapshot())
    resumed.phase = "evaluation"
    resumed.add("validator", 3, 2)
    assert resumed.by_phase == {"modeling": {"experimenter": {"prompt": 11, "completion": 6}},
                                "evaluation": {"validator": {"prompt": 3, "completion": 2}}}
    assert resumed.usage == {"experimenter": 17, "validator": 5} and resumed.total == 22
