from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def summarize(records: list[dict], cfg: dict) -> dict:
    predict = [r for r in records if r.get("path") == "/predict"]
    ok = [r for r in predict if r.get("status") == 200]
    latencies = [r["latency_ms"] for r in predict]
    labels = Counter(r["label"] for r in ok)
    low_conf = [r for r in ok if r.get("confidence", 1) < cfg["low_confidence"]]
    summary = {
        "requests_total": len(records),
        "predict_requests": len(predict),
        "model_versions": dict(Counter(r.get("model_version") for r in predict)),
        "status_codes": dict(Counter(str(r.get("status")) for r in predict)),
        "error_rate": round(sum(r.get("status", 0) >= 500 for r in predict) / max(len(predict), 1), 4),
        "reject_rate": round(sum(r.get("status") == 422 for r in predict) / max(len(predict), 1), 4),
        "reject_reasons": dict(Counter(r.get("error") for r in predict if r.get("status") == 422)),
        "latency_ms": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95),
                       "max": round(max(latencies), 2) if latencies else 0.0},
        "label_share": {k: round(v / max(len(ok), 1), 3) for k, v in sorted(labels.items())},
        "low_confidence_share": round(len(low_conf) / max(len(ok), 1), 3),
        "needs_review_share": round(sum(bool(r.get("needs_review")) for r in ok) / max(len(ok), 1), 3),
        "mean_text_len": round(sum(r.get("text_len", 0) for r in predict) / max(len(predict), 1), 1),
    }
    alerts = []
    if summary["error_rate"] > cfg["max_error_rate"]:
        alerts.append(f"error_rate {summary['error_rate']} > {cfg['max_error_rate']}")
    if summary["reject_rate"] > cfg["max_reject_rate"]:
        alerts.append(f"reject_rate {summary['reject_rate']} > {cfg['max_reject_rate']}")
    if summary["latency_ms"]["p95"] > cfg["max_latency_p95_ms"]:
        alerts.append(f"latency p95 {summary['latency_ms']['p95']} > {cfg['max_latency_p95_ms']}")
    if summary["low_confidence_share"] > cfg["max_low_confidence_share"]:
        alerts.append(f"low_confidence_share {summary['low_confidence_share']} > {cfg['max_low_confidence_share']}")
    top = max(summary["label_share"].values(), default=0)
    if top > cfg["max_label_share"]:
        alerts.append(f"одна категория получает {top:.0%} обращений > {cfg['max_label_share']:.0%}")
    summary["status"] = "ALERT" if alerts else "OK"
    summary["alerts"] = alerts
    summary["action"] = cfg["rollback_rule"] if alerts else "действий не требуется"
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=str(ROOT / "logs" / "requests.jsonl"))
    p.add_argument("--out")
    p.add_argument("--fail-on-alert", action="store_true")
    args = p.parse_args()
    cfg = json.loads((ROOT / "configs" / "monitoring.json").read_text(encoding="utf-8"))
    records = [json.loads(l) for l in Path(args.log).read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = summarize(records, cfg)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    return 1 if args.fail_on_alert and summary["status"] == "ALERT" else 0


if __name__ == "__main__":
    sys.exit(main())
