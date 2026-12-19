from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import DAG, Param
except ImportError:
    from airflow import DAG
    from airflow.models.param import Param

try:
    from airflow.providers.standard.operators.bash import BashOperator
except ImportError:
    from airflow.operators.bash import BashOperator

PROJECT_DIR = os.getenv("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))
PYTHON = os.getenv("PIPELINE_PYTHON", "python")
VERSION = "{{ params.version }}"

with DAG(
    dag_id="ticket_router_pipeline",
    description="prepare -> train -> evaluate -> validate -> publish",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={"version": Param("v4", type="string", enum=["v1", "v2", "v3", "v4"])},
    default_args={"retries": 1, "retry_delay": timedelta(seconds=5)},
    tags=["ml-lifecycle"],
) as dag:
    def step(task_id: str, module: str, with_version: bool = True, retries: int | None = None):
        args = f"--version {VERSION}" if with_version else ""
        kwargs = {} if retries is None else {"retries": retries}
        return BashOperator(
            task_id=task_id,
            bash_command=f"cd '{PROJECT_DIR}' && '{PYTHON}' -m pipeline.{module} {args}",
            env={"MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONIOENCODING": "utf-8",
                 "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")},
            append_env=True,
            **kwargs,
        )

    prepare = step("prepare", "prepare", with_version=False)
    train = step("train", "train")
    evaluate = step("evaluate", "evaluate")
    validate = step("validate", "validate", retries=0)
    publish = step("publish", "publish")

    prepare >> train >> evaluate >> validate >> publish
