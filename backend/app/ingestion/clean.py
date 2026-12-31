"""Cleaning rules: English only, no near-empty reviews, no duplicates.

Every rule here is a pure function, so it can be unit-tested and the drop counts
reported per rule.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

MIN_WORDS = 4
MIN_CHARS = 20
MIN_ALPHA_RATIO = 0.5  # below this it is ASCII art / checkbox templates, not prose

# [b], [/b], [h1], [url=...], [spoiler], [*], [list] ... Steam's BBCode subset
_BBCODE = re.compile(r"\[/?[a-zA-Z0-9*]+(?:=[^\]]*)?\]")
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def strip_bbcode(text: str) -> str:
    return _BBCODE.sub(" ", text)


def clean_text(text: str) -> str:
    """Text we store and show: BBCode removed, whitespace tidied, case kept."""
    text = unicodedata.normalize("NFKC", strip_bbcode(text))
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def normalize_for_hash(text: str) -> str:
    """Aggressive form for duplicate detection: case, punctuation and spacing ignored."""
    text = unicodedata.normalize("NFKC", text).lower()
    return _NON_ALNUM.sub(" ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def is_near_empty(text: str) -> bool:
    return len(text) < MIN_CHARS or len(text.split()) < MIN_WORDS


def alpha_ratio(text: str) -> float:
    visible = [c for c in text if not c.isspace()]
    if not visible:
        return 0.0
    return sum(c.isalpha() for c in visible) / len(visible)


def in_sample(review_id: int, rate: float) -> bool:
    """Deterministic sampling: the same review is always in or out, across re-runs and syncs."""
    if rate >= 1.0:
        return True
    return zlib.crc32(str(review_id).encode()) / 2**32 < rate


@dataclass
class CleanResult:
    kept: list[dict[str, Any]] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    total_in: int = 0


def clean_records(
    records: Iterable[dict[str, Any]],
    is_english: Callable[[str], bool],
    *,
    sample_rate: float = 1.0,
) -> CleanResult:
    """Apply rules in a fixed order and count the first rule that drops each review.

    Order: near-empty -> low letter ratio -> not English -> duplicate -> sampled out.
    Cheap rules run before the language detector, and dedupe runs before sampling, so which
    copy of a duplicate survives does not depend on the sample.
    """
    res = CleanResult()
    candidates: list[dict[str, Any]] = []
    for rec in records:
        res.total_in += 1
        text = clean_text(rec.get("text", ""))
        if is_near_empty(text):
            res.dropped["near_empty"] += 1
            continue
        if alpha_ratio(text) < MIN_ALPHA_RATIO:
            res.dropped["low_alpha"] += 1
            continue
        if not is_english(text):
            res.dropped["not_english"] += 1
            continue
        candidates.append({**rec, "text": text, "text_hash": text_hash(text)})

    # Keep the earliest review for each normalized text.
    candidates.sort(key=lambda r: (r["created_at"], r["review_id"]))
    seen: set[str] = set()
    for rec in candidates:
        if rec["text_hash"] in seen:
            res.dropped["duplicate"] += 1
            continue
        seen.add(rec["text_hash"])
        if not in_sample(rec["review_id"], sample_rate):
            res.dropped["sampled_out"] += 1
            continue
        res.kept.append(rec)
    return res


def make_english_detector() -> Callable[[str], bool]:
    """Lingua restricted to languages common on Steam: faster and more accurate than all 75.

    Steam's own `language` field is chosen by the reviewer and is often wrong, so it is
    re-checked here.
    """
    from lingua import Language, LanguageDetectorBuilder

    langs = [
        Language.ENGLISH,
        Language.SPANISH,
        Language.PORTUGUESE,
        Language.GERMAN,
        Language.FRENCH,
        Language.ITALIAN,
        Language.RUSSIAN,
        Language.UKRAINIAN,
        Language.POLISH,
        Language.TURKISH,
        Language.DUTCH,
        Language.SWEDISH,
        Language.CHINESE,
        Language.JAPANESE,
        Language.KOREAN,
        Language.INDONESIAN,
        Language.TAGALOG,
        Language.CZECH,
        Language.HUNGARIAN,
        Language.ROMANIAN,
    ]
    detector = (
        LanguageDetectorBuilder.from_languages(*langs).with_preloaded_language_models().build()
    )

    def is_english(text: str) -> bool:
        return detector.detect_language_of(text[:2000]) == Language.ENGLISH

    return is_english
