from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data" / "processed"
EVAL_PATH = ROOT / "eval" / "eval_v1.jsonl"
EVAL_VERSION = "eval_v1"
WORK_DIR = ROOT / "artifacts" / "work"
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "artifacts" / "models")).resolve()
RUNS_EVIDENCE_DIR = ROOT / "artifacts" / "pipeline_runs"

EXPERIMENT = "support-ticket-router"
REGISTERED_MODEL = "support-ticket-router"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_config(version: str) -> dict:
    path = CONFIG_DIR / f"{version}.json"
    if not path.exists():
        sys.exit(f"Нет конфига {path}")
    cfg = read_json(path)
    cfg["config_sha256"] = sha256_file(path)
    return cfg


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    commit = run("rev-parse", "HEAD") or os.getenv("GIT_COMMIT", "unknown")
    dirty = bool(run("status", "--porcelain", "--untracked-files=no")) if commit != "unknown" else None
    return {"git_commit": commit, "git_dirty": dirty}


def env_info() -> dict:
    import mlflow
    import pandas
    import sklearn
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pandas.__version__,
        "mlflow": mlflow.__version__,
        "platform": platform.platform(),
    }


def setup_mlflow():
    import mlflow
    os.chdir(ROOT)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    return mlflow
