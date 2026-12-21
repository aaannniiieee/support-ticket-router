from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    model_version: str | None
    log_path: Path
    review_threshold: float = 0.5
    max_body_chars: int = 10_000


def get_settings() -> Settings:
    return Settings(
        models_dir=Path(os.getenv("MODELS_DIR", ROOT / "artifacts" / "models")),
        model_version=os.getenv("MODEL_VERSION") or None,
        log_path=Path(os.getenv("LOG_PATH", ROOT / "logs" / "requests.jsonl")),
        review_threshold=float(os.getenv("REVIEW_THRESHOLD", "0.5")),
    )


def resolve_version(settings: Settings) -> str:
    if settings.model_version:
        return settings.model_version
    champion = settings.models_dir / "champion.json"
    if not champion.exists():
        raise RuntimeError(f"нет {champion} и не задан MODEL_VERSION")
    return json.loads(champion.read_text(encoding="utf-8"))["version"]
