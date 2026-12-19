from __future__ import annotations

import argparse
import shutil
import sys

from pipeline.common import (CONFIG_DIR, RUNS_EVIDENCE_DIR, WORK_DIR, read_json, setup_mlflow,
                             write_json)


class GateBlocked(Exception):
    pass


def quality_gate(metrics: dict, gate: dict) -> tuple[bool, list[str]]:
    reasons = []
    value = metrics[gate["metric"]]
    if value < gate["threshold"]:
        reasons.append(f"{gate['metric']}={value:.3f} < порога {gate['threshold']}")
    if metrics["accuracy_normal"] < gate["min_accuracy_normal"]:
        reasons.append(f"accuracy_normal={metrics['accuracy_normal']:.3f} < {gate['min_accuracy_normal']}")
    if metrics["invalid_rejected_rate"] < gate["min_invalid_rejected_rate"]:
        reasons.append(f"invalid_rejected_rate={metrics['invalid_rejected_rate']:.2f} < "
                       f"{gate['min_invalid_rejected_rate']}")
    if metrics["latency_ms_max"] > gate["max_latency_ms"]:
        reasons.append(f"latency_ms_max={metrics['latency_ms_max']:.1f} > {gate['max_latency_ms']}")
    return not reasons, reasons


def main(version: str) -> dict:
    mlflow = setup_mlflow()
    out = WORK_DIR / version
    metrics = read_json(out / "metrics.json")
    gate_cfg = read_json(CONFIG_DIR / "gate.json")
    passed, reasons = quality_gate(metrics, gate_cfg)

    gate = {"version": version, "passed": passed, "reasons": reasons,
            "metric": gate_cfg["metric"], "threshold": gate_cfg["threshold"],
            "value": metrics[gate_cfg["metric"]], "gate_config": gate_cfg,
            "run_id": metrics["run_id"], "model_sha256": metrics["model_sha256"]}
    write_json(out / "gate.json", gate)
    evidence = RUNS_EVIDENCE_DIR / version
    evidence.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "gate.json", evidence / "gate.json")
    with mlflow.start_run(run_id=metrics["run_id"]):
        mlflow.set_tag("quality_gate", "passed" if passed else "blocked")
        mlflow.log_metric("gate_threshold", gate_cfg["threshold"])
        mlflow.log_artifact(str(out / "gate.json"), artifact_path="eval")

    if passed:
        print(f"[validate] {version}: PASSED ({gate_cfg['metric']} {gate['value']:.3f} >= {gate_cfg['threshold']})")
        return gate
    raise GateBlocked(f"[validate] {version}: BLOCKED - " + "; ".join(reasons))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    try:
        main(p.parse_args().version)
    except GateBlocked as e:
        print(e)
        sys.exit(1)
