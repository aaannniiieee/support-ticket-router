from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import MODELS_DIR, RUNS_EVIDENCE_DIR, WORK_DIR, read_json

RELEASE_DIR = ROOT / "release"
SERVICE_DIR = ROOT / "artifacts" / "service"
RUN_FILES = ("metrics.json", "gate.json", "predictions.jsonl", "confusion_matrix.csv", "errors.md")


def main() -> None:
    for work in sorted(p for p in WORK_DIR.iterdir() if p.is_dir()):
        dest = RUNS_EVIDENCE_DIR / work.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in RUN_FILES:
            if (work / name).exists():
                shutil.copy2(work / name, dest / name)
        print(f"pipeline_runs/{work.name}")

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
