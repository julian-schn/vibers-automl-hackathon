"""German localization (issue #43): locale parity, used keys exist, German explanations and summaries."""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import joblib
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src import store
from src.agents.base import AgentContext
from src.agents.run_summary import summarize_run
from src.agents.translator import explain, template

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
KEY = re.compile(r'^\s*"([\w.]+)":', re.M)


def _keys(name: str) -> list[str]:
    return KEY.findall((FRONTEND / "js" / "locales" / name).read_text(encoding="utf-8"))


def test_locales_have_identical_keys():
    en, de = _keys("en.js"), _keys("de.js")
    assert len(en) > 100
    assert len(en) == len(set(en)), "duplicate key in en.js"
    assert len(de) == len(set(de)), "duplicate key in de.js"
    assert set(en) ^ set(de) == set()


def test_every_used_key_exists_in_english():
    en = set(_keys("en.js"))
    used = set()
    for path in [FRONTEND / "index.html", *(FRONTEND / "js").glob("*.js")]:
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r'(?<![\w.])t\("([\w.]+)"', text))
        used |= set(re.findall(r'data-i18n(?:-aria)?="([\w.]+)"', text))
    assert len(used) > 100
    assert used - en == set()


def test_translator_template_german_and_default_english():
    de = template("A", 0.9, ("B", 0.05), [("qty", 3)], lang="de")
    assert de.startswith("Vorhersage A mit 90 % Sicherheit") and "zweitwahrscheinlichste Klasse: B" in de
    assert "Einflussreichste Eingaben" in de and "qty=3" in de
    assert template("A", 0.9, None, []).startswith("Predicted A with 90% confidence")


def test_translator_llm_gets_german_instruction(outputs):
    seen = {}

    def fake_try_llm(agent, ctx, call):
        llm = Mock()
        llm.chat.side_effect = lambda system, user, meter=None: seen.update(system=system) or "Antwort."
        return call(llm)

    with patch("src.agents.translator.try_llm", fake_try_llm):
        assert explain("A", 0.9, None, [], AgentContext(), lang="de") == "Antwort."
    assert seen["system"].endswith("Answer in German.")


def test_predict_endpoint_explains_in_german(tiny_df, outputs):
    from src.api.main import app

    train, test = tiny_df.iloc[:450], tiny_df.iloc[450:].drop(columns="label")
    cols = [c for c in train.columns if c not in ("label", "row_id")]
    mid = store.new_id("mdl")
    store.model_dir(mid).mkdir(parents=True)
    joblib.dump(DummyClassifier(strategy="prior").fit(train[cols], train["label"]), store.model_dir(mid) / "model.joblib")
    store.write_json(store.model_dir(mid) / "meta.json", {
        "model_id": mid, "run_id": "run_x", "target": "label", "id_column": "row_id", "classes": ["A", "B", "C"],
        "metrics": {}, "params": {}, "drivers": ["qty"], "input_columns": cols, "class_weights": None,
        "created_at": "2026-12-05T00:00:00", "fit_seconds": 0.0,
    })
    rows = test.head(2).astype(object).where(test.head(2).notna(), None).to_dict("records")
    client = TestClient(app)
    de = client.post(f"/models/{mid}/predict", json={"rows": rows, "lang": "de"})
    assert de.status_code == 200, de.text
    assert all(p["explanation"].startswith("Vorhersage ") for p in de.json()["predictions"])
    en = client.post(f"/models/{mid}/predict", json={"rows": rows})
    assert all(p["explanation"].startswith("Predicted ") for p in en.json()["predictions"])
    assert client.post(f"/models/{mid}/predict", json={"rows": rows, "lang": "fr"}).status_code == 422


def test_run_summary_caches_per_language(outputs):
    run = SimpleNamespace(id="run_i18n", model_id="mdl_i18n")
    store.write_json(store.run_dir(run.id) / "cv_report.json", {"metrics": {"macro_f1": .9}, "labels": ["A", "B"]})
    store.write_json(store.model_dir(run.model_id) / "meta.json", {"target": "label", "model_name": "lightgbm"})
    llm = Mock(model="test/model", transcript=[{"tokens": 10}])
    llm.chat.side_effect = lambda system, user: "Auf Deutsch." if "Answer in German" in system else "In English."
    with patch("src.agents.run_summary.get_llm", return_value=llm):
        assert summarize_run(run, "de").text == "Auf Deutsch."
        assert summarize_run(run).text == "In English."
        assert summarize_run(run, "de").text == "Auf Deutsch."  # cached
    assert llm.chat.call_count == 2
    assert "Answer in German" not in llm.chat.call_args_list[1].args[0]
    assert (store.run_dir(run.id) / "summary.json").is_file()
    assert (store.run_dir(run.id) / "summary_de.json").is_file()
