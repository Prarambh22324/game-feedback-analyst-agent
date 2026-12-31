from datetime import UTC, datetime

import pytest

from app.ingestion.patches import PatchFile, PatchSpec, assign_version, load_patches


def P(version, day):
    return PatchSpec(game="g", version=version, released_at=day)


def test_date_string_becomes_utc_midnight():
    p = P("1.0", "2025-03-04")
    assert p.released_at == datetime(2025, 3, 4, tzinfo=UTC)


def test_assign_version_picks_latest_patch_at_or_before():
    patches = [P("2.0", "2025-06-01"), P("1.0", "2025-01-01"), P("3.0", "2025-09-01")]
    ts = lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC)  # noqa: E731
    assert assign_version(ts("2024-12-31T23:59:59"), patches) is None
    assert assign_version(ts("2025-01-01T00:00:00"), patches) == "1.0"  # boundary is inclusive
    assert assign_version(ts("2025-05-31T12:00:00"), patches) == "1.0"
    assert assign_version(ts("2025-06-15T00:00:00"), patches) == "2.0"
    assert assign_version(ts("2026-01-01T00:00:00"), patches) == "3.0"


def test_duplicate_versions_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        PatchFile(patches=[P("1.0", "2025-01-01"), P("1.0", "2025-02-01")])


def test_unknown_game_rejected(tmp_path):
    f = tmp_path / "patches.yaml"
    f.write_text("patches:\n  - {game: nope, version: '1', released_at: '2025-01-01'}\n")
    with pytest.raises(ValueError, match="unknown games"):
        load_patches(f, {"fallout76"})
