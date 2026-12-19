from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.text import normalize_batch


def build_features(cfg: dict):
    kw = {"analyzer": cfg["analyzer"], "ngram_range": tuple(cfg["ngram_range"]),
          "lowercase": cfg.get("lowercase", True)}
    if cfg["kind"] == "count":
        return CountVectorizer(**kw)
    if cfg["kind"] == "tfidf":
        return TfidfVectorizer(sublinear_tf=cfg.get("sublinear_tf", False), **kw)
    raise ValueError(f"unknown features kind: {cfg['kind']}")


def build_classifier(cfg: dict, seed: int):
    if cfg["kind"] == "multinomial_nb":
        return MultinomialNB(alpha=cfg["alpha"])
    if cfg["kind"] == "logreg":
        return LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"],
                                  class_weight=cfg.get("class_weight"), random_state=seed)
    raise ValueError(f"unknown model kind: {cfg['kind']}")


def build_preprocessing(name: str | None):
    if name in (None, "none"):
        return None
    if name == "translit_v1":
        return FunctionTransformer(normalize_batch)
    raise ValueError(f"unknown preprocessing: {name}")


def build_model(config: dict) -> Pipeline:
    steps = []
    pre = build_preprocessing(config.get("preprocessing"))
    if pre is not None:
        steps.append(("preprocessing", pre))
    steps += [
        ("features", build_features(config["features"])),
        ("clf", build_classifier(config["model"], config["seed"])),
    ]
    return Pipeline(steps)


def flat_params(config: dict) -> dict:
    out = {"version": config["version"], "seed": config["seed"],
           "train_fraction": config["train_fraction"],
           "preprocessing": config.get("preprocessing", "none")}
    for section in ("features", "model"):
        for k, v in config[section].items():
            out[f"{section}.{k}"] = v
    return out
