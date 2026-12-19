from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from pipeline.common import (DATA_DIR, MODELS_DIR, REGISTERED_MODEL, ROOT, WORK_DIR, git_info,
                             read_json, setup_mlflow, sha256_file, write_json)

CHAMPION_FILE = MODELS_DIR / "champion.json"
HISTORY_FILE = ROOT / "artifacts" / "service" / "release_history.jsonl"


class PublishRefused(Exception):
    pass


def current_champion() -> dict | None:
    return read_json(CHAMPION_FILE) if CHAMPION_FILE.exists() else None


def switch_champion(mlflow, version: str, action: str) -> dict:
    release = read_json(MODELS_DIR / version / "release.json")
    old = current_champion()
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", release["registry_version"])
    previous = None
    if old and old["version"] != version:
        client.set_registered_model_alias(REGISTERED_MODEL, "previous", old["registry_version"])
        previous = {"version": old["version"], "registry_version": old["registry_version"]}
    elif old:
        previous = old.get("previous")
    state = {"version": version, "registry_version": release["registry_version"],
             "run_id": release["run_id"], "previous": previous,
             "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_json(CHAMPION_FILE, state)
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"at": state["updated_at"], "action": action, "champion": version,
                            "registry_version": release["registry_version"],
                            "previous": previous["version"] if previous else None},
                           ensure_ascii=False) + "\n")
    return state


def main(version: str) -> dict:
    mlflow = setup_mlflow()
    work = WORK_DIR / version
    gate_path = work / "gate.json"
    if not gate_path.exists():
        raise PublishRefused(f"[publish] {version}: нет gate.json, сначала validate")
    gate = read_json(gate_path)
    run_info = read_json(work / "run.json")
    model_sha = sha256_file(work / "model.joblib")

    if not gate["passed"]:
        raise PublishRefused(f"[publish] {version}: quality gate не пройден, выпуск запрещен")
    if gate["model_sha256"] != model_sha:
        raise PublishRefused(f"[publish] {version}: модель изменилась после validate, повторите evaluate и validate")

    dest = MODELS_DIR / version
    if (dest / "release.json").exists():
        release = read_json(dest / "release.json")
        if release["model_sha256"] != model_sha:
            raise PublishRefused(f"[publish] {version} уже выпущена с другой моделью. "
                                 "Выпущенные версии не перезаписываются, заведите новую версию.")
        champ = current_champion()
        if not champ or champ["version"] != version:
            switch_champion(mlflow, version, "publish")
        print(f"[publish] {version}: уже выпущена (registry v{release['registry_version']}), без изменений")
        return release

    mv = mlflow.register_model(run_info["model_uri"], REGISTERED_MODEL)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "release", version)
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "run_id", run_info["run_id"])
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "model_sha256", model_sha)

    manifest = read_json(DATA_DIR / "manifest.json")
    release = {
        "version": version,
        "registry_name": REGISTERED_MODEL,
        "registry_version": mv.version,
        "run_id": run_info["run_id"],
        "model_uri": run_info["model_uri"],
        "model_sha256": model_sha,
        "data_version": manifest["data_version"],
        "train_sha256": manifest["train_sha256"],
        "eval_version": manifest["eval_version"],
        "eval_sha256": manifest["eval_sha256"],
        "macro_f1": gate["value"],
        "gate_threshold": gate["threshold"],
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **git_info(),
    }
    tmp = MODELS_DIR / f".{version}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy2(work / "model.joblib", tmp / "model.joblib")
    write_json(tmp / "release.json", release)
    tmp.rename(dest)

    switch_champion(mlflow, version, "publish")
    print(f"[publish] {version}: выпущена как {REGISTERED_MODEL} v{mv.version}, alias champion")
    return release


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    try:
        main(p.parse_args().version)
    except PublishRefused as e:
        print(e)
        sys.exit(1)
