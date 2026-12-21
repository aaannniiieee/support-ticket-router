from __future__ import annotations

import pandas as pd

from pipeline.datagen import generate
from pipeline.prepare import split_by_core
from pipeline.publish import decide


def test_split_has_no_shared_core_phrases():
    df = pd.DataFrame(generate(60, seed=42))
    train, holdout, cores = split_by_core(df, cores_per_label=3, seed=42)
    assert set(train["core_id"]).isdisjoint(holdout["core_id"])
    assert set(holdout["core_id"]) == set(cores)
    assert len(train) + len(holdout) == len(df)
    assert holdout["label"].nunique() == 5


def test_split_is_deterministic():
    df = pd.DataFrame(generate(60, seed=42))
    assert split_by_core(df, 3, 42)[2] == split_by_core(df, 3, 42)[2]


def test_publish_new_version_is_released():
    assert decide(None, "sha", {"version": "v1"}) == "release"


def test_rerun_of_published_version_does_not_touch_champion():
    assert decide({"model_sha256": "sha"}, "sha", {"version": "v4"}) == "noop"


def test_published_version_cannot_be_overwritten():
    assert decide({"model_sha256": "old"}, "new", {"version": "v4"}) == "refuse"


def test_first_release_without_champion_becomes_champion():
    assert decide({"model_sha256": "sha"}, "sha", None) == "make_champion"
