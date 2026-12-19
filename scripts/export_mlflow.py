from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import EXPERIMENT, REGISTERED_MODEL, setup_mlflow

KEEP_TAGS = ("model_version", "quality_gate", "git_commit", "git_dirty", "data_version", "train_sha256",
             "eval_version", "eval_sha256", "config_sha256", "preprocessing_version", "features_version",
             "model_sha256", "env.python", "env.sklearn", "command")


def main() -> None:
    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    out = {"experiment": {"name": exp.name, "id": exp.experiment_id,
                          "tracking_uri": mlflow.get_tracking_uri()}, "runs": [], "registry": {}}
    for r in runs:
        out["runs"].append({
            "run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
            "params": dict(sorted(r.data.params.items())),
            "metrics": {k: round(v, 4) for k, v in sorted(r.data.metrics.items())},
            "tags": {k: r.data.tags[k] for k in KEEP_TAGS if k in r.data.tags},
        })
    rm = client.get_registered_model(REGISTERED_MODEL)
    out["registry"] = {
        "name": rm.name,
        "aliases": dict(rm.aliases),
        "versions": [{"version": v.version, "run_id": v.run_id, "tags": dict(v.tags)}
                     for v in sorted(client.search_model_versions(f"name='{REGISTERED_MODEL}'"),
                                     key=lambda v: int(v.version))],
    }
    path = ROOT / "artifacts" / "mlflow" / "mlflow_export.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"runs={len(out['runs'])}, registry versions={len(out['registry']['versions'])}, "
          f"aliases={out['registry']['aliases']} -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
