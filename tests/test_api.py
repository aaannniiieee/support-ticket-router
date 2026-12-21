from __future__ import annotations

import json

from pipeline.datagen import LABELS


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "v4"}


def test_version_has_lineage(client):
    body = client.get("/version").json()
    assert body["model_version"] == "v4"
    assert body["registry_version"] == 3
    for key in ("run_id", "model_sha256", "data_version", "eval_version", "git_commit"):
        assert body[key]


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "Списали деньги дважды за одну поездку"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in LABELS
    assert 0 < body["confidence"] <= 1
    assert body["model_version"] == "v4"
    assert body["request_id"] == r.headers["x-request-id"]
    assert body["needs_review"] == (body["confidence"] < 0.5)


def test_low_confidence_goes_to_review(client):
    r = client.post("/predict", json={"text": "qwerty asdf zxcv"})
    body = r.json()
    assert r.status_code == 200
    assert body["confidence"] < 0.5 and body["needs_review"] is True


def test_reject_details_differ(client):
    details = {client.post("/predict", json={"text": t}).json()["detail"]
               for t in ("   ", "!!!", "а" * 1001)}
    assert len(details) == 3


def test_request_id_is_propagated(client):
    r = client.post("/predict", json={"text": "не работают тормоза"}, headers={"x-request-id": "abc123"})
    assert r.json()["request_id"] == "abc123"


def test_empty_text_rejected_without_model_call(client, log_path):
    r = client.post("/predict", json={"text": "   "})
    assert r.status_code == 422
    assert r.json()["error"] == "empty_text"
    last = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["error"] == "empty_text"
    assert "label" not in last


def test_no_letters_rejected(client):
    r = client.post("/predict", json={"text": "!!! ??? 123"})
    assert r.status_code == 422
    assert r.json()["error"] == "no_letters"


def test_too_long_rejected(client):
    r = client.post("/predict", json={"text": "а" * 1001})
    assert r.status_code == 422
    assert r.json()["error"] == "text_too_long"


def test_schema_errors(client):
    for payload in ({}, {"text": 123}, {"txt": "привет"}, {"text": "а" * 10_001}):
        r = client.post("/predict", json=payload)
        assert r.status_code == 422
        assert r.json()["error"] == "invalid_request"
    r = client.post("/predict", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_log_record_fields(client, log_path):
    client.post("/predict", json={"text": "хочу забронировать велосипед"})
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    for key in ("ts", "request_id", "status", "latency_ms", "model_version", "run_id", "label", "confidence"):
        assert key in rec
    assert rec["status"] == 200 and rec["model_version"] == "v4"


def test_rollback_by_env(make_client):
    with make_client("v1") as c:
        assert c.get("/health").json()["model_version"] == "v1"
        assert c.post("/predict", json={"text": "сломалась педаль"}).json()["model_version"] == "v1"
