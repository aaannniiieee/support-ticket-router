from __future__ import annotations

import argparse
import json
import sys
import time

import httpx


def wait_ready(client: httpx.Client, timeout: float) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.time() > deadline:
            raise SystemExit("сервис не поднялся")
        time.sleep(1)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--expect-version")
    p.add_argument("--expect-run-id")
    p.add_argument("--wait", type=float, default=30)
    args = p.parse_args()
    client = httpx.Client(base_url=args.url, timeout=10)
    wait_ready(client, args.wait)

    checks = []
    health = client.get("/health")
    checks.append(("GET /health -> 200", health.status_code == 200, health.json()))
    version = client.get("/version").json()
    checks.append(("GET /version", True, version))
    if args.expect_version:
        checks.append((f"версия = {args.expect_version}", version["model_version"] == args.expect_version,
                       version["model_version"]))
    if args.expect_run_id:
        checks.append((f"run_id = {args.expect_run_id}", version["run_id"] == args.expect_run_id, version["run_id"]))
    ok = client.post("/predict", json={"text": "Списали деньги дважды за одну поездку"})
    body = ok.json()
    checks.append(("POST /predict -> 200 и request_id", ok.status_code == 200 and bool(body.get("request_id")), body))
    checks.append(("категория = payment", body.get("label") == "payment", body.get("label")))
    bad = client.post("/predict", json={"text": "   "})
    checks.append(("пустой текст -> 422", bad.status_code == 422, bad.json()))

    failed = 0
    for name, passed, detail in checks:
        failed += not passed
        print(f"[{'OK' if passed else 'FAIL'}] {name}: {json.dumps(detail, ensure_ascii=False)}")
    print("SMOKE PASSED" if not failed else f"SMOKE FAILED ({failed})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
