from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from pipeline.common import read_json, CONFIG_DIR
from pipeline.datagen import generate
from pipeline.modeling import build_model


def _publish_fake(models_dir, version: str, registry_version: int) -> None:
    cfg = read_json(CONFIG_DIR / "v4.json")
    rows = generate(20, seed=7)
    model = build_model(cfg).fit([r["text"] for r in rows], [r["label"] for r in rows])
    target = models_dir / version
    target.mkdir(parents=True)
    joblib.dump(model, target / "model.joblib")
    (target / "release.json").write_text(json.dumps({
        "version": version, "registry_name": "support-ticket-router",
        "registry_version": registry_version, "run_id": f"test-run-{version}",
        "model_sha256": "test", "data_version": "tickets_v1", "eval_version": "eval_v1",
        "macro_f1": 0.95, "git_commit": "test", "published_at": "2026-12-19T00:00:00",
    }), encoding="utf-8")


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    _publish_fake(d, "v1", 1)
    _publish_fake(d, "v4", 3)
    (d / "champion.json").write_text(json.dumps({"version": "v4", "registry_version": 3}), encoding="utf-8")
    return d


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "requests.jsonl"


@pytest.fixture
def make_client(models_dir, log_path, monkeypatch):
    def factory(model_version: str | None = None) -> TestClient:
        monkeypatch.setenv("MODELS_DIR", str(models_dir))
        monkeypatch.setenv("LOG_PATH", str(log_path))
        if model_version:
            monkeypatch.setenv("MODEL_VERSION", model_version)
        else:
            monkeypatch.delenv("MODEL_VERSION", raising=False)
        from app.main import app
        return TestClient(app)
    return factory


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c
