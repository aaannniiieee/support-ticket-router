from __future__ import annotations

import re

_MULTI = [("shch", "щ"), ("sch", "щ"), ("yo", "е"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
          ("ch", "ч"), ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("iu", "ю"), ("ia", "я")]
_SINGLE = str.maketrans({
    "a": "а", "b": "б", "v": "в", "g": "г", "d": "д", "e": "е", "z": "з", "i": "и", "j": "й",
    "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "r": "р", "s": "с", "t": "т",
    "u": "у", "f": "ф", "h": "х", "c": "ц", "y": "ы", "w": "в", "x": "кс", "q": "к",
})
_LATIN_WORD = re.compile(r"[a-z]+")


def _translit_word(match: re.Match) -> str:
    word = match.group(0)
    for src, dst in _MULTI:
        word = word.replace(src, dst)
    return word.translate(_SINGLE)


def normalize_text(text: str) -> str:
    return _LATIN_WORD.sub(_translit_word, text.lower()).replace("ё", "е")


def normalize_batch(texts):
    return [normalize_text(t) for t in texts]
