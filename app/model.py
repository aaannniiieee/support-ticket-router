from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

MAX_TEXT_LEN = 1000

REJECT_DETAILS = {
    "empty_text": "текст пустой или состоит только из пробелов",
    "text_too_long": f"текст длиннее {MAX_TEXT_LEN} символов",
    "no_letters": "в тексте нет ни одной буквы",
}


class InvalidInput(ValueError):
    @property
    def detail(self) -> str:
        return REJECT_DETAILS.get(str(self), str(self))


def validate_input(text: str | None) -> str:
    if text is None or not text.strip():
        raise InvalidInput("empty_text")
    text = text.strip()
    if len(text) > MAX_TEXT_LEN:
        raise InvalidInput("text_too_long")
    if not any(ch.isalpha() for ch in text):
        raise InvalidInput("no_letters")
    return text


@dataclass
class Prediction:
    label: str
    confidence: float


class TicketClassifier:
    def __init__(self, model, version: str, meta: dict | None = None):
        self.model = model
        self.version = version
        self.meta = meta or {}

    @classmethod
    def load(cls, model_dir: Path) -> "TicketClassifier":
        meta_path = model_dir / "release.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        model = joblib.load(model_dir / "model.joblib")
        return cls(model, version=meta.get("version", model_dir.name), meta=meta)

    def predict(self, text: str) -> Prediction:
        clean = validate_input(text)
        proba = self.model.predict_proba([clean])[0]
        best = int(proba.argmax())
        return Prediction(label=str(self.model.classes_[best]), confidence=round(float(proba[best]), 4))
