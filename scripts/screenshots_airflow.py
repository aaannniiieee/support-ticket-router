from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

DAG = "ticket_router_pipeline"
PAGES = {
    "airflow_dag_grid.png": f"/dags/{DAG}",
    "airflow_dag_graph.png": f"/dags/{DAG}?tab=graph",
    "airflow_runs.png": f"/dags/{DAG}/runs",
    "airflow_run_success_v4.png": f"/dags/{DAG}/runs/1_success_v4",
    "airflow_run_blocked_v3.png": f"/dags/{DAG}/runs/2_blocked_v3",
    "airflow_run_blocked_v3_validate.png": f"/dags/{DAG}/runs/2_blocked_v3/tasks/validate",
    "airflow_run_rerun_v4.png": f"/dags/{DAG}/runs/3_rerun_v4",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8080")
    p.add_argument("--out", default="artifacts/airflow")
    args = p.parse_args()
    out = Path(args.out) / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        for name, path in PAGES.items():
            try:
                page.goto(args.base + path, wait_until="networkidle", timeout=60_000)
                page.wait_for_timeout(2500)
                page.screenshot(path=str(out / name), full_page=True)
                print(f"saved {name}")
            except Exception as e:
                print(f"skip {name}: {e}")
        browser.close()


if __name__ == "__main__":
    main()
