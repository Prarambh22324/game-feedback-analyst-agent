"""Citation checking (structural). Runs on every answer, verifier on or off.

A citation survives only if its review ID was returned by a tool in this run. Anything else
(an invented ID, an ID copied from a review's text, an ID from an earlier conversation) is
removed, and the removal is reported. The semantic check (does the review support the
sentence?) is the separate verifier, feature 3.

Accepted forms: [#123], [#123, #456], [#123,456], [123] is NOT accepted (too ambiguous with
ordinary bracketed numbers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CITE_GROUP = re.compile(r"\[\s*#\s*\d+(?:\s*,\s*#?\s*\d+)*\s*\]")
ID = re.compile(r"\d+")


@dataclass
class CitationCheck:
    answer: str
    kept: list[int] = field(default_factory=list)  # unique, in order of first use
    removed: list[int] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "kept": self.kept,
            "removed": self.removed,
            "uncited_sentences": self.uncited_sentences,
        }


def check_citations(answer: str, allowed: set[int]) -> CitationCheck:
    kept: list[int] = []
    removed: list[int] = []

    def repl(m: re.Match) -> str:
        ids = [int(x) for x in ID.findall(m.group(0))]
        good = [i for i in ids if i in allowed]
        for i in ids:
            target = kept if i in allowed else removed
            if i not in target:
                target.append(i)
        return "".join(f"[#{i}]" for i in good)

    cleaned = CITE_GROUP.sub(repl, answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)  # space left before punctuation
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return CitationCheck(
        answer=cleaned, kept=kept, removed=removed, uncited_sentences=uncited_claims(cleaned)
    )


SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# Sentences about what players say or feel are claims that need a review behind them.
CLAIM_WORDS = re.compile(
    r"\b(players?|reviewers?|reviews?|users?|people|complain\w*|report\w*|say|says|said|"
    r"feel\w*|criticiz\w*|frustrat\w*|prais\w*|love\w*|hate\w*|bugs?|crash\w*|issues?)\b",
    re.IGNORECASE,
)
# Tool statistics: percentages, decimals, "N reviews". Not bare numbers, which would let
# game names like "Cyberpunk 2077" or "Fallout 76" pass as evidence.
NUMBERISH = re.compile(
    r"\d+(\.\d+)?\s*%|[-+]?\b\d+\.\d+\b|\b\d[\d,]*\s+(reviews?|players?|complaints?)\b",
    re.IGNORECASE,
)


META = re.compile(r"\b(I|I'm|my|me|you|your|please)\b", re.IGNORECASE)


def uncited_claims(answer: str) -> list[str]:
    """Heuristic flag, not a verdict: sentences that talk about what players say but carry no
    citation and no tool number. The UI marks them; the verifier (feature 3) checks the rest."""
    out = []
    for sent in SENTENCE.split(answer):
        s = sent.strip()
        if len(s) < 25 or "[#" in s or s.endswith(":"):
            continue
        if META.search(s):  # talks to the user or about the assistant, not about players
            continue
        if CLAIM_WORDS.search(s) and not NUMBERISH.search(s):
            out.append(s)
    return out
