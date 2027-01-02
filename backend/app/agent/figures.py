"""Figures check: does the answer repeat the tools' rankings and numbers faithfully?

The citation verifier checks that each cited review supports its sentence. It cannot see a
different failure, found while taking the README screenshot: the tool ranked topics A, B, C
and the answer presented them as B, C, A, with every citation valid. This module compares the
answer with the structured tool output of the same run. It is pure and deterministic (no LLM),
so it is cheap enough to run on every answer.

Three kinds of claims are checked:

- order: a numbered list, or ordinal words ("the top complaint", "the second priority",
  "lastly", "rank 2"), that places topics differently from the tool's ranking. The ranking is
  the one the tool was asked for: fix-priority score, complaint count, or size of change for
  rising/falling topics. Tied values count as equal. Topics are matched by their exact label,
  or, for a paraphrased list item, by the topic that all of its cited example reviews belong to.
- superlative: "the highest % recommended", "the most positive reviews", "the lowest
  sentiment" attached to a game or patch, checked against that group's value.
- figure: a percentage, percentage-point change, p-value, decimal score or "N reviews" that
  matches no number in the run's tool output (after rounding). Differences between two values
  of the same field (a before/after change) are accepted. Quoted review text, patch names and
  numbers from the question are ignored.

It reports; it does not rewrite. A flag is a mismatch with the tool output, shown to the reader.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- data model


@dataclass
class Call:
    """One successful tool call: what the check needs from it."""

    tool: str
    args: dict[str, Any]
    data: dict[str, Any]


@dataclass
class RankItem:
    label: str
    value: float  # higher = ranked higher
    shown: str  # the value as a reader would recognise it
    example_ids: frozenset[int] = frozenset()


@dataclass
class Ranking:
    what: str  # e.g. "fix-priority score", used in messages
    items: list[RankItem]

    def get(self, label: str) -> RankItem | None:
        return next((i for i in self.items if i.label == label), None)

    def rank_range(self, label: str) -> tuple[int, int] | None:
        """(best, worst) rank, 1-based; tied values share a range."""
        item = self.get(label)
        if item is None:
            return None
        better = sum(1 for i in self.items if i.value > item.value + 1e-9)
        ties = sum(1 for i in self.items if abs(i.value - item.value) <= 1e-9)
        return better + 1, better + ties


@dataclass
class Issue:
    kind: str  # order | rank | superlative | figure
    sentence: str
    detail: str

    def to_json(self) -> dict:
        return {"kind": self.kind, "sentence": self.sentence, "detail": self.detail}


@dataclass
class FigureCheck:
    checked: dict[str, int] = field(
        default_factory=lambda: {"order": 0, "superlative": 0, "figure": 0}
    )
    issues: list[Issue] = field(default_factory=list)

    @property
    def total_checked(self) -> int:
        return sum(self.checked.values())

    def to_json(self) -> dict:
        return {
            "checked": dict(self.checked),
            "issues": [i.to_json() for i in self.issues],
        }


# ---------------------------------------------------------------- text helpers


def _norm(s: str) -> str:
    s = s.lower().replace("\u2019", "'")
    s = re.sub(r"[*_`\"\u201c\u201d]", " ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    return re.sub(r"\s+", " ", s)


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


CITE = re.compile(r"\[#(\d+)\]")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"#\[(])")
NUMBERED = re.compile(r"^\s*(?:#+\s*)?\**\s*(\d{1,2})[.)]\s+")
QUOTED = re.compile(r"\"[^\"\n]{3,}\"|\u201c[^\u201d\n]{3,}\u201d")


def _sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            out.extend(s.strip() for s in SENT_SPLIT.split(para) if s.strip())
    return out


def _short(s: str, n: int = 240) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "\u2026"


# ---------------------------------------------------------------- rankings from tool data


def _fmt(v: float) -> str:
    return f"{v:g}"


def rankings_from(calls: Iterable[Call]) -> list[Ranking]:
    out: list[Ranking] = []
    for c in calls:
        d = c.data
        if c.tool == "cluster_complaints" and d.get("clusters"):
            fix = c.args.get("order") == "fix_priority"
            items = []
            for cl in d["clusters"]:
                fp = cl.get("fix_priority") or {}
                if fix and fp.get("score") is not None:
                    val, shown = float(fp["score"]), f"score {_fmt(fp['score'])}"
                else:
                    val, shown = float(cl["complaints"]), f"{cl['complaints']} complaints"
                items.append(
                    RankItem(_norm(cl["label"]), val, shown, frozenset(cl.get("example_ids", [])))
                )
            out.append(Ranking("fix-priority score" if fix else "complaint count", items))
        if c.tool == "compare_patches":
            for key, sign, what in (
                ("rising_complaints", 1, "rise"),
                ("falling_complaints", -1, "fall"),
            ):
                rows = d.get(key) or []
                if rows:
                    items = [
                        RankItem(
                            _norm(r["label"]),
                            sign * float(r["change_pp"]),
                            f"{_fmt(r['change_pp'])} pp",
                            frozenset(r.get("example_ids", [])),
                        )
                        for r in rows
                    ]
                    out.append(Ranking(f"size of {what}", items))
    return out


# ---------------------------------------------------------------- order and rank claims

RANK1 = re.compile(
    r"\b(top (?:complaint|issue|problem|priority|concern|topic)s?\b"
    r"(?!\s+(?:\d|two|three|four|five))"
    r"|number one|#1\b|first priority|fix first|highest priority|highest fix|"
    r"biggest|largest|most (?:common|frequent|pressing|urgent|important|mentioned|cited)|"
    r"main (?:complaint|issue|problem|topic)|primary (?:complaint|issue|problem|concern)|"
    r"(?:rose|grew|increased|fell|dropped) the most|prioriti[sz]e fixing|"
    r"should (?:first )?(?:prioriti[sz]e|fix|address))",
    re.IGNORECASE,
)
ORDINALS = [
    (2, re.compile(r"\b(second|2nd|#2\b)", re.IGNORECASE)),
    (3, re.compile(r"\b(third|3rd|#3\b)", re.IGNORECASE)),
    (4, re.compile(r"\b(fourth|4th|#4\b)", re.IGNORECASE)),
    (5, re.compile(r"\b(fifth|5th|#5\b)", re.IGNORECASE)),
]
EXPLICIT_RANK = re.compile(r"\brank(?:ed)?\s*(?:no\.?\s*)?#?\s*(\d{1,2})\b", re.IGNORECASE)
LAST = re.compile(r"\b(lastly|finally)\b", re.IGNORECASE)
FOLLOWED = re.compile(r"\bfollowed by\b", re.IGNORECASE)


def _labels_in(text: str, labels: list[str]) -> list[str]:
    """Known labels in `text`, in order of first appearance; a label that is part of a longer
    matched label is not counted twice."""
    t = _norm(text)
    hits = []
    for lab in labels:
        pos = t.find(lab)
        if pos >= 0:
            hits.append((pos, lab))
    hits.sort()
    out: list[str] = []
    for _pos, lab in hits:
        if not any(lab != o and lab in o for o in out):
            out.append(lab)
    return out


def _item_by_citations(text: str, rankings: list[Ranking]) -> str | None:
    """The one topic whose example reviews this text cites, if its citations point to one."""
    ids = {int(x) for x in CITE.findall(text)}
    owners = {item.label for r in rankings for item in r.items if ids & item.example_ids}
    return owners.pop() if len(owners) == 1 else None


def _numbered_items(answer: str) -> list[list[str]]:
    """Numbered lists as lists of item texts (marker line plus its paragraph)."""
    lists: list[list[str]] = []
    current: list[str] | None = None
    open_item = False
    for line in answer.split("\n"):
        if NUMBERED.match(line):
            if current is None:
                current = []
                lists.append(current)
            current.append(line)
            open_item = True
        elif not line.strip():
            open_item = False  # a blank line closes the item, not the list
        elif current is not None and (open_item or line.startswith((" ", "\t"))):
            current[-1] += "\n" + line
        else:
            current, open_item = None, False  # an unindented paragraph ends the list
    return [lst for lst in lists if len(lst) >= 2]


def _pair_violation(rankings: list[Ranking], first: str, second: str) -> tuple[Ranking, str] | None:
    """If every ranking holding both labels ranks `second` strictly above `first`."""
    shared = [r for r in rankings if r.get(first) and r.get(second)]
    if not shared:
        return None
    bad = [r for r in shared if r.get(second).value > r.get(first).value + 1e-9]
    if len(bad) < len(shared):
        return None
    r = bad[0]
    return r, (
        f'"{first}" is placed before "{second}", but the tool ranks "{second}" higher by '
        f"{r.what} ({r.get(second).shown} vs {r.get(first).shown})"
    )


def _rank_violation(
    rankings: list[Ranking], label: str, claimed: int
) -> tuple[Ranking, str] | None:
    holding = [r for r in rankings if r.get(label)]
    if not holding:
        return None
    for r in holding:
        lo, hi = r.rank_range(label)
        if lo <= claimed <= hi:
            return None
    r = holding[0]
    lo, hi = r.rank_range(label)
    actual = f"#{lo}" if lo == hi else f"#{lo}-{hi} (tied)"
    top = max(r.items, key=lambda i: i.value)
    extra = f'; #1 is "{top.label}" ({top.shown})' if lo != 1 else ""
    return r, (
        f'"{label}" is presented as #{claimed}, but the tool ranks it {actual} by {r.what} '
        f"({r.get(label).shown}){extra}"
    )


def check_order(answer: str, rankings: list[Ranking], out: FigureCheck) -> None:
    labels = sorted({i.label for r in rankings for i in r.items}, key=len, reverse=True)
    if not labels:
        return
    seen_pairs: set[tuple[str, str]] = set()
    in_lists: set[str] = set()

    # 1. Numbered lists: pairwise order.
    for items in _numbered_items(answer):
        mapped: list[tuple[str, str]] = []  # (label, item text)
        for text in items:
            head = text.split("\n")[0]
            labs = _labels_in(head, labels) or _labels_in(text, labels)
            lab = labs[0] if len(labs) == 1 else None
            if lab is None and not labs:
                lab = _item_by_citations(text, rankings)
            if lab:
                mapped.append((lab, text))
        for i in range(len(mapped)):
            for j in range(i + 1, len(mapped)):
                a, b = mapped[i][0], mapped[j][0]
                if a == b or (a, b) in seen_pairs:
                    continue
                if not any(r.get(a) and r.get(b) for r in rankings):
                    continue
                seen_pairs.add((a, b))
                out.checked["order"] += 1
                v = _pair_violation(rankings, a, b)
                if v:
                    out.issues.append(Issue("order", _short(mapped[j][1].split("\n")[0]), v[1]))
        in_lists.update(lab for lab, _ in mapped)
        # Explicit "rank N" inside list items
        for lab, text in mapped:
            m = EXPLICIT_RANK.search(text.split("\n")[0])
            if m:
                out.checked["order"] += 1
                v = _rank_violation(rankings, lab, int(m.group(1)))
                if v:
                    out.issues.append(Issue("rank", _short(text.split("\n")[0]), v[1]))

    # 2. Prose: ordinal words in a sentence that names one topic.
    claimed: list[tuple[int, str, str]] = []  # (position, label, sentence)
    list_lines = {ln for items in _numbered_items(answer) for t in items for ln in t.split("\n")}
    for sent in _sentences(answer):
        if any(sent in ln or ln.strip() in sent for ln in list_lines if ln.strip()):
            continue
        labs = _labels_in(sent, labels)
        if not labs:
            # a paraphrased topic: identified by the example reviews the sentence cites
            by_cite = _item_by_citations(sent, rankings)
            labs = [by_cite] if by_cite else []
        if not labs:
            continue
        if len(labs) >= 2 and (FOLLOWED.search(sent) or RANK1.search(sent)):
            for i in range(len(labs) - 1):
                a, b = labs[i], labs[i + 1]
                if (a, b) in seen_pairs or not any(r.get(a) and r.get(b) for r in rankings):
                    continue
                seen_pairs.add((a, b))
                out.checked["order"] += 1
                v = _pair_violation(rankings, a, b)
                if v:
                    out.issues.append(Issue("order", _short(sent), v[1]))
            continue
        if len(labs) != 1:
            continue
        lab = labs[0]
        pos = None
        m = EXPLICIT_RANK.search(sent)
        if m:
            pos = int(m.group(1))
        else:
            for n, rx in ORDINALS:
                if rx.search(sent):
                    pos = n
                    break
            if pos is None and RANK1.search(sent):
                pos = 1
            if pos is None and LAST.search(sent) and claimed:
                pos = max(p for p, _, _ in claimed) + 1
                claimed.append((pos, lab, sent))
                continue  # "lastly" is relative: checked pairwise below, not as an absolute rank
        if pos is None:
            continue
        claimed.append((pos, lab, sent))
        out.checked["order"] += 1
        v = _rank_violation(rankings, lab, pos)
        if v:
            out.issues.append(Issue("rank", _short(sent), v[1]))

    # Pairwise check of the prose sequence, for items not already flagged by rank.
    flagged = {i.sentence for i in out.issues}
    claimed.sort(key=lambda x: x[0])
    for i in range(len(claimed)):
        for j in range(i + 1, len(claimed)):
            (pa, a, _), (pb, b, sb) = claimed[i], claimed[j]
            if pa == pb or a == b or (a, b) in seen_pairs:
                continue
            if not any(r.get(a) and r.get(b) for r in rankings):
                continue
            seen_pairs.add((a, b))
            out.checked["order"] += 1
            v = _pair_violation(rankings, a, b)
            if v and _short(sb) not in flagged:
                out.issues.append(Issue("order", _short(sb), v[1]))
                flagged.add(_short(sb))


# ---------------------------------------------------------------- superlatives over groups

SUP = re.compile(
    r"\b(highest|most|best|greatest|largest|biggest|lowest|least|worst|smallest|fewest)\b"
    r"((?:\W+\w+){0,5}?)\W+(recommend\w*|positive|negative|neutral|sentiment)\b",
    re.IGNORECASE,
)
MAX_WORDS = {"highest", "most", "best", "greatest", "largest", "biggest"}
CHANGE_WORDS = re.compile(
    r"\b(drop|decline|increase|rise|change|fall|improvement|dip|shift|jump|gain|loss)\w*\b",
    re.IGNORECASE,
)
METRIC = {
    "recommend": ("pct_recommended", "% recommended"),
    "positive": ("pct_positive", "% positive"),
    "negative": ("pct_negative", "% negative"),
    "neutral": ("pct_neutral", "% neutral"),
    "sentiment": ("avg_sentiment", "average sentiment"),
}


def _group_pattern(name: str, kind: str) -> re.Pattern:
    if kind == "patch":
        return re.compile(rf"(?<![\w.]){re.escape(name)}(?![\w]|\.\d)", re.IGNORECASE)
    # games: match the slug or its spaced name loosely ("cyberpunk2077" ~ "Cyberpunk 2077")
    letters = r"[^a-z0-9]*".join(re.escape(ch) for ch in _compact(name))
    return re.compile(letters, re.IGNORECASE)


def check_superlatives(answer: str, calls: list[Call], out: FigureCheck) -> None:
    for c in calls:
        if c.tool != "analyze_sentiment":
            continue
        kind = c.data.get("group_by")
        groups = c.data.get("groups") or []
        if kind not in ("game", "patch") or len(groups) < 2:
            continue
        pats = [(g, _group_pattern(str(g["group"]), kind)) for g in groups]
        for sent in _sentences(QUOTED.sub(" ", answer)):
            for m in SUP.finditer(sent):
                if CHANGE_WORDS.search(m.group(2) or ""):
                    continue
                key = next(k for k in METRIC if m.group(3).lower().startswith(k))
                field_name, shown = METRIC[key]
                # the group named closest before the superlative
                best = None
                for g, p in pats:
                    for gm in p.finditer(sent[: m.start()]):
                        if best is None or gm.start() > best[1]:
                            best = (g, gm.start())
                if best is None:
                    continue
                g = best[0]
                vals = [x.get(field_name) for x in groups if x.get(field_name) is not None]
                if g.get(field_name) is None or not vals:
                    continue
                want_max = m.group(1).lower() in MAX_WORDS
                target = max(vals) if want_max else min(vals)
                out.checked["superlative"] += 1
                if abs(g[field_name] - target) > 1e-9:
                    winner = next(x for x in groups if x.get(field_name) == target)
                    out.issues.append(
                        Issue(
                            "superlative",
                            _short(sent),
                            f"{g['group']} is said to have the {m.group(1).lower()} {shown} "
                            f"({_fmt(g[field_name])}), but {winner['group']} has "
                            f"{_fmt(target)}",
                        )
                    )


# ---------------------------------------------------------------- figures

SKIP_KEYS = {"review_ids", "example_ids", "cluster_id", "report_id", "pages", "download_url"}
PCT = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
PP = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*(?:pp\b|percentage[- ]points?\b)", re.IGNORECASE)
PVAL = re.compile(
    r"\bp(?:-value)?\s*(?:=|:|of)\s*(\d*\.?\d+(?:\s*[x\u00d7]\s*10\^?-?\d+|e-?\d+)?)",
    re.IGNORECASE,
)
DEC = re.compile(r"(?<![\w.])([-+]?\d+\.\d+)(?![\w.]|\s*(?:%|pp\b|percent))", re.IGNORECASE)
COUNT = re.compile(
    r"(?<![\w.,])(\d[\d,]*)\s+(?:\w+\s+)?(reviews?|complaints?|mentions?)\b", re.IGNORECASE
)
VERSIONISH = re.compile(r"\b(?:patch|update|version|v)\s*$", re.IGNORECASE)


def _numbers(obj: Any, key: str = "") -> Iterable[tuple[str, float]]:
    if key in SKIP_KEYS:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            yield key, float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numbers(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v, key)


def _same_field_diffs(obj: Any) -> Iterable[float]:
    """Differences between values of the same field in sibling records (before/after dicts,
    rows of one list): the changes a reader may compute from a table."""
    if isinstance(obj, dict):
        dicts = [v for v in obj.values() if isinstance(v, dict)]
        yield from _diffs_among(dicts)
        for v in obj.values():
            yield from _same_field_diffs(v)
    elif isinstance(obj, list):
        dicts = [v for v in obj if isinstance(v, dict)]
        yield from _diffs_among(dicts)
        for v in obj:
            yield from _same_field_diffs(v)


def _diffs_among(dicts: list[dict]) -> Iterable[float]:
    if len(dicts) < 2:
        return
    keys = set().union(*(d.keys() for d in dicts)) - SKIP_KEYS
    for k in keys:
        vals = [
            d[k]
            for d in dicts
            if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)
        ]
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                yield abs(vals[i] - vals[j])


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _parse(s: str) -> float | None:
    s = s.replace(",", "").replace(" ", "")
    m = re.match(r"^(\d*\.?\d+)[x\u00d7]10\^?(-?\d+)$", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    try:
        return float(s)
    except ValueError:
        return None


def _matches(x: float, text: str, pool: list[float], scientific: bool = False) -> bool:
    ax = abs(x)
    if scientific or (0 < ax < 0.01):
        return any(v > 0 and abs(v - ax) <= 0.06 * v for v in pool)
    tol = 0.5 * 10 ** (-_decimals(text)) + 1e-9
    return any(abs(v - ax) <= tol for v in pool)


def patches_from_catalog(catalog: str) -> set[str]:
    """Patch names from the agent's catalog lines: "- slug (Name): 2.5 | 2.51 | ..."."""
    names: set[str] = set()
    for line in catalog.splitlines():
        if "): " in line:
            names.update(p.strip() for p in line.split("): ", 1)[1].split("|") if p.strip())
    return names - {"no patches"}


def _strip_patch_names(text: str, names: set[str]) -> str:
    """Remove patch names (and their leading version number, "6.10" of "6.10 Breach") so a
    version is never read as a statistic. A name followed by % or pp is left alone."""
    variants = set(names)
    for n in names:
        first = n.split()[0]
        if re.fullmatch(r"v?\d+(?:\.\d+)+", first):
            variants.add(first)
    for name in sorted(variants, key=len, reverse=True):
        text = re.sub(
            rf"(?<![\w.]){re.escape(name)}(?![\w]|\.\d|\s*(?:%|pp\b|percent))",
            " ",
            text,
            flags=re.IGNORECASE,
        )
    return text


def check_figures(
    answer: str,
    calls: list[Call],
    out: FigureCheck,
    *,
    question: str = "",
    review_texts: Iterable[str] = (),
    known_patches: Iterable[str] = (),
) -> None:
    values: list[float] = []
    diffs: list[float] = []
    patch_names: set[str] = set(known_patches)
    for c in calls:
        for _, v in _numbers(c.data):
            values.append(abs(v))
            if 0 < abs(v) <= 1:
                values.append(abs(v) * 100)  # a fraction reported as a percentage
        diffs.extend(_same_field_diffs(c.data))
        for k in ("patch", "patch_after", "patch_before"):
            if isinstance(c.args.get(k), str):
                patch_names.add(c.args[k])
        _collect_patches(c.data, patch_names)
    if not values:
        return
    pool = values + [abs(d) for d in diffs]

    text = QUOTED.sub(" ", answer)
    text = CITE.sub(" ", text)
    text = _strip_patch_names(text, patch_names)

    q_nums = {n for n in re.findall(r"\d+(?:\.\d+)?", question)}
    rev_nums = set()
    for t in review_texts:
        rev_nums.update(re.findall(r"\d+(?:\.\d+)?", t))

    taken: list[tuple[int, int]] = []

    def claim(m: re.Match, raw: str, scientific: bool = False) -> None:
        start, end = m.span(1)
        if any(s <= start < e for s, e in taken):
            return
        taken.append((start, end))
        if VERSIONISH.search(text[max(0, start - 10) : start]):
            return
        x = _parse(raw)
        if x is None or raw.replace("+", "").replace("-", "") in q_nums:
            return
        out.checked["figure"] += 1
        if _matches(x, raw, pool, scientific) or raw.lstrip("+-") in rev_nums:
            return
        sent = next((s for s in _sentences(answer) if raw.lstrip("+-") in s), raw)
        out.issues.append(
            Issue(
                "figure",
                _short(sent),
                f"{raw.strip()} does not match any number in the tool output",
            )
        )

    for m in PVAL.finditer(text):
        raw = m.group(1)
        claim(m, raw, scientific=bool(re.search(r"[e\u00d7x]", raw)))
    for rx in (PCT, PP):
        for m in rx.finditer(text):
            claim(m, m.group(1))
    for m in COUNT.finditer(text):
        claim(m, m.group(1))
    for m in DEC.finditer(text):
        claim(m, m.group(1))


def _collect_patches(obj: Any, acc: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("patch", "group") and isinstance(v, str) and re.search(r"\d", v):
                acc.add(v)
            else:
                _collect_patches(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _collect_patches(v, acc)


# ---------------------------------------------------------------- entry point


def check(
    answer: str,
    calls: list[Call],
    *,
    question: str = "",
    review_texts: Iterable[str] = (),
    known_patches: Iterable[str] = (),
) -> FigureCheck:
    out = FigureCheck()
    calls = [c for c in calls if c.data]
    check_order(answer, rankings_from(calls), out)
    check_superlatives(answer, calls, out)
    check_figures(
        answer,
        calls,
        out,
        question=question,
        review_texts=list(review_texts),
        known_patches=known_patches,
    )
    return out
