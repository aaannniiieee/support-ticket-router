from __future__ import annotations

import pytest

from app.model import InvalidInput, validate_input
from app.text import normalize_text
from pipeline.datagen import generate


def test_translit_normalization():
    assert normalize_text("ne mogu voiti v akkaunt") == "не могу воити в аккаунт"
    assert normalize_text("Ошибка ПЛАТЕЖА") == "ошибка платежа"
    assert normalize_text("вернитe") == "верните"


@pytest.mark.parametrize("text,reason", [
    (None, "empty_text"), ("", "empty_text"), ("   \n", "empty_text"),
    ("!!! ???", "no_letters"), ("а" * 1001, "text_too_long"),
])
def test_validate_input_rejects(text, reason):
    with pytest.raises(InvalidInput, match=reason):
        validate_input(text)


def test_validate_input_strips():
    assert validate_input("  тормоза  ") == "тормоза"


def test_datagen_is_deterministic():
    assert generate(5, seed=42) == generate(5, seed=42)
    assert generate(5, seed=42) != generate(5, seed=43)
