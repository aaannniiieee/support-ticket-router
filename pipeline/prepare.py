from __future__ import annotations

import json
import random

import pandas as pd

from pipeline.common import (CONFIG_DIR, DATA_DIR, EVAL_PATH, EVAL_VERSION, read_json,
                             sha256_file, write_json)
from pipeline.datagen import LABELS, generate

EVAL_FIELDS = {"id", "case_type", "text", "expected", "note"}
CASE_TYPES = {"normal", "boundary", "security", "invalid"}


def check_eval() -> int:
    ids = set()
    lines = EVAL_PATH.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        case = json.loads(line)
        missing = EVAL_FIELDS - case.keys()
        assert not missing, f"eval строка {n}: нет полей {missing}"
        assert case["id"] not in ids, f"eval: повтор id {case['id']}"
        assert case["case_type"] in CASE_TYPES, f"eval {case['id']}: неизвестный case_type"
        assert case["expected"] in LABELS + ["reject"], f"eval {case['id']}: неизвестная метка"
        ids.add(case["id"])
    assert 8 <= len(ids) <= 20, f"в eval {len(ids)} случаев, нужно 8-20"
    return len(ids)


def split_by_core(df: pd.DataFrame, cores_per_label: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = random.Random(seed)
    holdout_cores = []
    for label in LABELS:
        cores = sorted(df.loc[df["label"] == label, "core_id"].unique())
        holdout_cores += sorted(rng.sample(cores, cores_per_label))
    is_holdout = df["core_id"].isin(holdout_cores)
    train, holdout = df[~is_holdout], df[is_holdout]
    assert not set(train["core_id"]) & set(holdout["core_id"]), "исходная фраза попала и в train, и в holdout"
    return train, holdout, holdout_cores


def main() -> dict:
    cfg = read_json(CONFIG_DIR / "data.json")
    df = pd.DataFrame(generate(cfg["n_per_label"], cfg["seed"]))
    train, holdout, holdout_cores = split_by_core(df, cfg["holdout_cores_per_label"], cfg["seed"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("holdout", holdout)):
        part.sort_values("id").to_csv(DATA_DIR / f"{name}.csv", index=False, lineterminator="\n")

    manifest = {
        "data_version": cfg["data_version"],
        "seed": cfg["seed"],
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "split": "by_core",
        "holdout_cores": holdout_cores,
        "train_sha256": sha256_file(DATA_DIR / "train.csv"),
        "holdout_sha256": sha256_file(DATA_DIR / "holdout.csv"),
        "eval_version": EVAL_VERSION,
        "eval_cases": check_eval(),
        "eval_sha256": sha256_file(EVAL_PATH),
    }
    old = read_json(DATA_DIR / "manifest.json") if (DATA_DIR / "manifest.json").exists() else None
    write_json(DATA_DIR / "manifest.json", manifest)
    status = "без изменений" if old == manifest else "обновлены"
    print(f"[prepare] данные {status}: train={len(train)}, holdout={len(holdout)}, "
          f"eval={manifest['eval_cases']} случаев, train_sha256={manifest['train_sha256'][:12]}")
    return manifest


if __name__ == "__main__":
    main()
