"""Load and validate the hand-verified patch file, and assign reviews to patches by date.

A review belongs to the latest patch released at or before its `updated_at`. The stored text
is the latest edit, so the edit time is when that opinion was written. For unedited reviews
`updated_at == created_at`.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import UTC, date, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator, model_validator


class PatchSpec(BaseModel):
    game: str
    version: str
    released_at: datetime
    source_url: str | None = None
    verified: bool = False
    notes: str | None = None

    @field_validator("released_at", mode="before")
    @classmethod
    def _to_utc(cls, v: object) -> object:
        if isinstance(v, date) and not isinstance(v, datetime):
            return datetime(v.year, v.month, v.day, tzinfo=UTC)
        if isinstance(v, str) and len(v) == 10:
            return datetime.fromisoformat(v).replace(tzinfo=UTC)
        return v

    @field_validator("released_at")
    @classmethod
    def _require_tz(cls, v: datetime) -> datetime:
        return v if v.tzinfo else v.replace(tzinfo=UTC)


class PatchFile(BaseModel):
    patches: list[PatchSpec]

    @model_validator(mode="after")
    def _unique_versions(self) -> PatchFile:
        seen: set[tuple[str, str]] = set()
        for p in self.patches:
            key = (p.game, p.version)
            if key in seen:
                raise ValueError(f"duplicate patch {key}")
            seen.add(key)
        return self


class GameSpec(BaseModel):
    slug: str
    name: str
    steam_appid: int
    fetch_since: date
    sample_rate: float = 1.0


def load_games(path: Path) -> list[GameSpec]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [GameSpec(**g) for g in data["games"]]


def load_patches(path: Path, known_games: set[str]) -> list[PatchSpec]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {"patches": []}
    pf = PatchFile(**data)
    unknown = {p.game for p in pf.patches} - known_games
    if unknown:
        raise ValueError(f"patches.yaml names unknown games: {sorted(unknown)}")
    return pf.patches


def assign_version(ts: datetime, patches: list[PatchSpec]) -> str | None:
    """Reference version of the SQL rule, for tests: latest patch with released_at <= ts."""
    ordered = sorted(patches, key=lambda p: p.released_at)
    idx = bisect_right([p.released_at for p in ordered], ts) - 1
    return ordered[idx].version if idx >= 0 else None


# Same rule in SQL, run in the database so a corrected patches.yaml reassigns every review
# without fetching again.
ASSIGN_PATCHES_SQL = """
UPDATE reviews r
SET patch_id = (
    SELECT p.id FROM patches p
    WHERE p.game_id = r.game_id AND p.released_at <= r.updated_at
    ORDER BY p.released_at DESC
    LIMIT 1
)
WHERE r.game_id = :game_id
"""
