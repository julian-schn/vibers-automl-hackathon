import io
import time

from fastapi.testclient import TestClient


def _records(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def _wait(client, run_id, status, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] in (status, "failed"):
            return run
        time.sleep(0.3)
    raise TimeoutError(run)


def test_end_to_end_with_gates(tiny_df, outputs):
    from src.api.main import app

    client = TestClient(app)
    csv = tiny_df.to_csv(index=False).encode()
    test_csv = tiny_df.drop(columns=["label"]).to_csv(index=False).encode()
    ds = client.post("/datasets", files={"file": ("train.csv", io.BytesIO(csv))}).json()
    te = client.post("/datasets", files={"file": ("test.csv", io.BytesIO(test_csv))}).json()
    assert ds["n_rows"] == len(tiny_df)

    run = client.post("/runs", json={"dataset_id": ds["dataset_id"], "test_dataset_id": te["dataset_id"],
                                     "prompt": "predict the label"}).json()
    rid = run["id"]

    run = _wait(client, rid, "awaiting_approval")
    assert run["phase"] == "business_understanding"
    for path in ("model-card", "project"):  # #36: not built before deployment
        r = client.get(f"/runs/{rid}/{path}")
        assert r.status_code == 409 and "not produced yet" in r.json()["detail"]
    spec = client.get(f"/runs/{rid}/task-spec").json()
    assert spec["target"] == "label"
    spec["group_column"] = "batch_wave"
    assert client.put(f"/runs/{rid}/task-spec", json=spec).status_code == 200
    assert client.post(f"/runs/{rid}/gates/G1/approve", json={"approved": True}).status_code == 200

    run = _wait(client, rid, "awaiting_approval")
    assert run["phase"] == "data_understanding"
    assert client.get(f"/runs/{rid}/profile").json()["cv_strategy"]["group_column"] == "batch_wave"
    assert client.get(f"/runs/{rid}/profile/llm").json()["token_estimate"] <= 4000
    assert "def validate" in client.get(f"/runs/{rid}/schema").text
    assert client.post(f"/runs/{rid}/gates/G2/approve", json={"approved": True}).status_code == 200

    run = _wait(client, rid, "completed")
    assert run["status"] == "completed", run["error"]
    assert all(g["status"] in ("passed", "failed") for g in run["gates"])
    g3 = next(g for g in run["gates"] if g["id"] == "G3")
    assert g3["status"] == "passed" and "leakage checks passed" in g3["reason"]
    import json
    from src import store
    feature_set = json.loads((store.run_dir(rid) / "feature_set.json").read_text())
    assert {"raw", "date_diff", "missing_flag"} <= {f["origin"] for f in feature_set["features"]}
    assert (store.run_dir(rid) / "pipeline.yaml").exists()

    types = [e["type"] for e in client.get(f"/runs/{rid}/events/log").json()]
    assert types.count("gate_pending") == 2 and types[-1] == "run_completed"
    decisions = [e["data"] for e in client.get(f"/runs/{rid}/events/log").json() if e["type"] == "decision"]
    agents = {d["agent"] for d in decisions}
    assert {"requirements", "profiler", "feature", "experimenter", "validator", "orchestrator"} <= agents
    assert all(d["decision"] and d["rationale"] for d in decisions)
    assert client.get(f"/runs/{rid}/experiments").json()
    assert client.get(f"/runs/{rid}/evaluation").json()["confusion_matrix"]
    sub = client.get(f"/runs/{rid}/submission").text.strip().splitlines()
    assert sub[0] == "row_id,label" and len(sub) == len(tiny_df) + 1
    preview = client.get(f"/runs/{rid}/submission/preview").json()
    assert preview["columns"] == ["row_id", "label"]
    assert len(preview["rows"]) == 5
    assert preview["rows"][0]["row_id"] == "TR_000000"
    assert client.post(f"/runs/{rid}/summary").json() == {
        "source": "disabled", "text": None, "model": None, "tokens": 0,
    }
    card_resp = client.get(f"/runs/{rid}/model-card")
    assert card_resp.status_code == 200 and card_resp.headers["content-type"].startswith("text/markdown")
    assert "label" in card_resp.text
    proj = client.get(f"/runs/{rid}/project")
    assert proj.status_code == 200 and proj.headers["content-type"] == "application/zip"
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(proj.content)).namelist()
    assert {"predict.py", "model_card.md", "model/model.joblib"} <= set(names)

    pred = client.post(f"/models/{run['model_id']}/predict",
                       json={"rows": _records(tiny_df.drop(columns=["label"]).head(2))}).json()
    p = pred["predictions"][0]
    assert p["row_id"] == "TR_000000" and 0 <= p["confidence"] <= 1 and p["explanation"]


def test_gate_conflicts_and_404(outputs):
    from src.api.main import app

    client = TestClient(app)
    assert client.get("/runs/run_missing").status_code == 404
    assert client.post("/runs", json={"dataset_id": "ds_missing", "prompt": "x"}).status_code == 404
    assert client.get("/health").json() == {"status": "ok"}
