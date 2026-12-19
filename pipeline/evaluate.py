from __future__ import annotations

import argparse
import json
import shutil
import time

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from app.model import InvalidInput, TicketClassifier
from pipeline.common import (EVAL_PATH, RUNS_EVIDENCE_DIR, WORK_DIR, read_json, setup_mlflow,
                             write_json)
from pipeline.datagen import LABELS

SCORED_TYPES = {"normal", "boundary", "security"}


def run_cases(clf: TicketClassifier) -> list[dict]:
    rows = []
    for line in EVAL_PATH.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        t0 = time.perf_counter()
        try:
            pred = clf.predict(case["text"])
            predicted, confidence = pred.label, pred.confidence
        except InvalidInput as e:
            predicted, confidence = "reject", None
            case["reject_reason"] = str(e)
        case.update(predicted=predicted, confidence=confidence,
                    correct=predicted == case["expected"],
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3))
        rows.append(case)
    return rows


def compute_metrics(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["case_type"] in SCORED_TYPES]
    invalid = [r for r in rows if r["case_type"] == "invalid"]
    y_true = [r["expected"] for r in scored]
    y_pred = [r["predicted"] for r in scored]
    metrics = {
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "invalid_rejected_rate": sum(r["predicted"] == "reject" for r in invalid) / len(invalid),
        "latency_ms_mean": sum(r["latency_ms"] for r in scored) / len(scored),
        "latency_ms_max": max(r["latency_ms"] for r in scored),
        "n_scored": len(scored),
        "n_invalid": len(invalid),
        "n_errors": sum(not r["correct"] for r in scored),
    }
    for ct in ("normal", "boundary", "security"):
        part = [r for r in scored if r["case_type"] == ct]
        metrics[f"accuracy_{ct}"] = sum(r["correct"] for r in part) / len(part)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}


def errors_markdown(version: str, rows: list[dict]) -> str:
    lines = [f"# Ошибки {version} на eval_v1", "", "| id | тип | текст | ожидали | получили | уверенность |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if r["case_type"] in SCORED_TYPES and not r["correct"]:
            lines.append(f"| {r['id']} | {r['case_type']} | {r['text']} | {r['expected']} | "
                         f"{r['predicted']} | {r['confidence']} |")
    if len(lines) == 4:
        lines.append("| - | - | ошибок нет | - | - | - |")
    return "\n".join(lines) + "\n"


def main(version: str) -> dict:
    mlflow = setup_mlflow()
    out = WORK_DIR / version
    run_info = read_json(out / "run.json")
    clf = TicketClassifier.load(out)

    rows = run_cases(clf)
    metrics = compute_metrics(rows)
    scored = [r for r in rows if r["case_type"] in SCORED_TYPES]
    cm = pd.DataFrame(confusion_matrix([r["expected"] for r in scored],
                                       [r["predicted"] for r in scored], labels=LABELS),
                      index=[f"true_{x}" for x in LABELS], columns=[f"pred_{x}" for x in LABELS])

    with open(out / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cm.to_csv(out / "confusion_matrix.csv", lineterminator="\n")
    (out / "errors.md").write_text(errors_markdown(version, rows), encoding="utf-8", newline="\n")
    write_json(out / "metrics.json", {"version": version, "run_id": run_info["run_id"],
                                      "model_sha256": run_info["model_sha256"],
                                      "holdout_macro_f1": run_info["holdout_macro_f1"],
                                      "train_rows": run_info["train_rows"], **metrics})

    evidence = RUNS_EVIDENCE_DIR / version
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.jsonl", "confusion_matrix.csv", "metrics.json", "errors.md"):
        shutil.copy2(out / name, evidence / name)

    with mlflow.start_run(run_id=run_info["run_id"]):
        mlflow.log_metrics({f"eval_{k}": v for k, v in metrics.items()})
        for name in ("predictions.jsonl", "confusion_matrix.csv", "metrics.json", "errors.md"):
            mlflow.log_artifact(str(out / name), artifact_path="eval")

    print(f"[evaluate] {version}: macro-F1={metrics['macro_f1']:.3f}, "
          f"accuracy={metrics['accuracy']:.3f}, invalid_rejected={metrics['invalid_rejected_rate']:.0%}, "
          f"ошибок={metrics['n_errors']} из {metrics['n_scored']}")
    for r in scored:
        if not r["correct"]:
            print(f"   x {r['id']}: ждали {r['expected']}, получили {r['predicted']} "
                  f"({r['confidence']}) - {r['text'][:60]}")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    main(p.parse_args().version)
