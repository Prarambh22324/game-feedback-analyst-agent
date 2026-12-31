from app.ingestion.clean import (
    alpha_ratio,
    clean_records,
    clean_text,
    in_sample,
    is_near_empty,
    normalize_for_hash,
    text_hash,
)


def always_english(_: str) -> bool:
    return True


def rec(rid, text, created="2025-06-01T00:00:00+00:00"):
    return {"review_id": rid, "text": text, "created_at": created, "updated_at": created}


def test_clean_text_strips_bbcode_and_whitespace():
    raw = "[h1]Verdict[/h1]\n[b]Great[/b]   game, [url=https://x.y]link[/url]\n\n\n[spoiler]ok[/spoiler]"
    assert clean_text(raw) == "Verdict\nGreat game, link\nok"


def test_hash_ignores_case_punctuation_and_spacing():
    assert text_hash("Great game!!  10/10") == text_hash("great GAME 10 10")
    assert normalize_for_hash("Hello, World") == "hello world"
    assert text_hash("great game") != text_hash("bad game")


def test_near_empty():
    assert is_near_empty("10/10")
    assert is_near_empty("good game lol")  # 3 words
    assert is_near_empty("a b c d")  # 4 words but < 20 chars
    assert not is_near_empty("The servers keep crashing after the update")


def test_alpha_ratio_flags_ascii_art():
    template = "☐ Bad ☐ Ok ☑ Good\n☐ ☐ ☐ ☑ ☐ ☐ ----- ===== ★★★★☆"
    assert alpha_ratio(template) < 0.5
    assert alpha_ratio("Plain english sentence about bugs.") > 0.9


def test_clean_records_counts_each_rule_and_keeps_earliest_duplicate():
    records = [
        rec(1, "gg"),  # near-empty
        rec(2, "☑☑☑☑ ☐☐☐☐ ★★★★★ ----- ===== +++++ ##### !!!! ok"),  # low alpha
        rec(3, "Este juego es muy bueno, me encanta jugar"),  # not english (fake detector)
        rec(4, "Crashes every time I fast travel now.", "2025-06-03T00:00:00+00:00"),
        rec(5, "crashes EVERY time i fast travel now", "2025-06-02T00:00:00+00:00"),  # dup, earlier
        rec(6, "The new base building update is excellent."),
    ]
    res = clean_records(records, lambda t: "juego" not in t)
    assert res.total_in == 6
    assert dict(res.dropped) == {"near_empty": 1, "low_alpha": 1, "not_english": 1, "duplicate": 1}
    assert sorted(r["review_id"] for r in res.kept) == [5, 6]  # 5 is the earlier copy
    assert all(len(r["text_hash"]) == 64 for r in res.kept)


def test_sampling_is_deterministic_and_close_to_rate():
    ids = range(100_000, 120_000)
    picked = [i for i in ids if in_sample(i, 0.3)]
    assert picked == [i for i in ids if in_sample(i, 0.3)]
    assert 0.28 < len(picked) / 20_000 < 0.32
    assert all(in_sample(i, 1.0) for i in range(100))


def test_clean_records_sampling_counted():
    records = [rec(i, f"Review number {i} talks about performance issues") for i in range(1000)]
    res = clean_records(records, always_english, sample_rate=0.5)
    assert res.dropped["sampled_out"] + len(res.kept) == 1000
    assert 400 < len(res.kept) < 600
