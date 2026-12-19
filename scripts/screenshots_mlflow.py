from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 1600


def close_assistant(page) -> None:
    try:
        if page.get_by_text("MLflow Assistant", exact=True).first.is_visible():
            page.mouse.click(WIDTH - 37, 36)
            page.wait_for_timeout(1000)
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:5000")
    p.add_argument("--out", default=str(ROOT / "artifacts" / "screenshots"))
    args = p.parse_args()
    export = json.loads((ROOT / "artifacts" / "mlflow" / "mlflow_export.json").read_text(encoding="utf-8"))
    exp_id = export["experiment"]["id"]
    latest = {}
    for r in export["runs"]:
        if r["status"] == "FINISHED":
            latest[r["tags"].get("model_version")] = r["run_id"]
    ids = [latest[v] for v in ("v1", "v2", "v3", "v4") if v in latest]
    pages = {
        "mlflow_runs.png": (f"/#/experiments/{exp_id}/runs", 900),
        "mlflow_compare_runs.png": (f"/#/compare-runs?runs={json.dumps(ids)}&experiments={json.dumps([exp_id])}", 3200),
        "mlflow_run_v4.png": (f"/#/experiments/{exp_id}/runs/{latest['v4']}", 1800),
        "mlflow_run_v4_artifacts.png": (f"/#/experiments/{exp_id}/runs/{latest['v4']}/artifacts", 1000),
        "mlflow_run_v3_blocked.png": (f"/#/experiments/{exp_id}/runs/{latest['v3']}", 1800),
        "mlflow_registry.png": (f"/#/models/{export['registry']['name']}", 900),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 1000})
        page.goto(args.base, wait_until="load", timeout=60_000)
        page.wait_for_timeout(4000)
        close_assistant(page)
        for name, (path, height) in pages.items():
            page.set_viewport_size({"width": WIDTH, "height": height})
            page.goto(args.base + path, wait_until="load", timeout=60_000)
            page.wait_for_timeout(6000)
            close_assistant(page)
            page.screenshot(path=str(out / name))
            print(f"saved {name}")
        browser.close()


if __name__ == "__main__":
    main()
