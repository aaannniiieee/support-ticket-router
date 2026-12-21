from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import (EXPERIMENT, MODELS_DIR, REGISTERED_MODEL, RUNS_EVIDENCE_DIR, read_json,
                             setup_mlflow)

RELEASE_DIR = ROOT / "release"
SERVICE_DIR = ROOT / "artifacts" / "service"
RUN_FILES = ("metrics.json", "gate.json", "predictions.jsonl", "confusion_matrix.csv", "errors.md")


def evidence_runs(client) -> dict[str, str]:
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    chosen = {}
    for r in runs:
        version = r.data.tags.get("model_version")
        if r.info.status == "FINISHED" and version not in chosen:
            chosen[version] = r.info.run_id
    for mv in client.search_model_versions(f"name='{REGISTERED_MODEL}'"):
        chosen[mv.tags["release"]] = mv.run_id
    return chosen


def main() -> None:
    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()
    for version, run_id in sorted(evidence_runs(client).items()):
        dest = RUNS_EVIDENCE_DIR / version
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(client.download_artifacts(run_id, "eval", tmp))
            for name in RUN_FILES:
                if (local / name).exists():
                    shutil.copy2(local / name, dest / name)
        print(f"pipeline_runs/{version} <- run {run_id}")

    champion = read_json(MODELS_DIR / "champion.json")
    keep = [champion["version"]] + ([champion["previous"]["version"]] if champion.get("previous") else [])
    shutil.rmtree(RELEASE_DIR, ignore_errors=True)
    RELEASE_DIR.mkdir()
    for version in keep:
        shutil.copytree(MODELS_DIR / version, RELEASE_DIR / version)
    shutil.copy2(MODELS_DIR / "champion.json", RELEASE_DIR / "champion.json")
    SERVICE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODELS_DIR / "release_history.jsonl", SERVICE_DIR / "release_history.jsonl")
    print(f"release/: {', '.join(keep)} (champion = {champion['version']})")


if __name__ == "__main__":
    main()
