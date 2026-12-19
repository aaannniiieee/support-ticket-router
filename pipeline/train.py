from __future__ import annotations

import argparse
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from pipeline.common import (DATA_DIR, WORK_DIR, env_info, git_info, load_config, read_json,
                             setup_mlflow, sha256_file, write_json)
from pipeline.modeling import build_model, flat_params


def main(version: str) -> dict:
    mlflow = setup_mlflow()
    cfg = load_config(version)
    manifest = read_json(DATA_DIR / "manifest.json")
    train = pd.read_csv(DATA_DIR / "train.csv")
    holdout = pd.read_csv(DATA_DIR / "holdout.csv")

    if cfg["train_fraction"] < 1.0:
        train = pd.concat([
            g.sample(max(1, round(len(g) * cfg["train_fraction"])), random_state=cfg["seed"])
            for _, g in train.groupby("label")
        ])

    model = build_model(cfg)
    t0 = time.perf_counter()
    model.fit(train["text"], train["label"])
    train_seconds = time.perf_counter() - t0
    holdout_f1 = f1_score(holdout["label"], model.predict(holdout["text"]), average="macro")

    out = WORK_DIR / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    model_sha = sha256_file(out / "model.joblib")

    with mlflow.start_run(run_name=f"{version}-{time.strftime('%Y%m%d-%H%M%S')}") as run:
        mlflow.log_params(flat_params(cfg))
        mlflow.set_tags({
            "model_version": version,
            "description": cfg["description"],
            "config_sha256": cfg["config_sha256"],
            "preprocessing_version": cfg.get("preprocessing", "none"),
            "features_version": f"{cfg['features']['kind']}-{cfg['features']['analyzer']}-"
                                f"{cfg['features']['ngram_range'][0]}{cfg['features']['ngram_range'][1]}",
            "data_version": manifest["data_version"],
            "data_seed": str(manifest["seed"]),
            "train_sha256": manifest["train_sha256"],
            "eval_version": manifest["eval_version"],
            "eval_sha256": manifest["eval_sha256"],
            "model_sha256": model_sha,
            "command": " ".join(sys.argv),
            **{k: str(v) for k, v in git_info().items()},
            **{f"env.{k}": v for k, v in env_info().items()},
        })
        mlflow.log_metrics({"holdout_macro_f1": holdout_f1, "train_rows": len(train),
                            "train_seconds": train_seconds,
                            "model_size_kb": (out / "model.joblib").stat().st_size / 1024})
        mlflow.log_artifact(f"configs/{version}.json", artifact_path="config")
        mlflow.log_artifact(str(DATA_DIR / "manifest.json"), artifact_path="data")
        info = mlflow.sklearn.log_model(model, name="model",
                                        input_example=np.array(["Не проходит оплата картой"]),
                                        skops_trusted_types=["app.text.normalize_batch"])

    run_info = {"version": version, "run_id": run.info.run_id, "model_uri": info.model_uri,
                "model_sha256": model_sha, "holdout_macro_f1": round(holdout_f1, 4),
                "train_rows": len(train)}
    write_json(out / "run.json", run_info)
    print(f"[train] {version}: holdout macro-F1={holdout_f1:.3f}, "
          f"train_rows={len(train)}, run_id={run.info.run_id}")
    return run_info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    main(p.parse_args().version)
