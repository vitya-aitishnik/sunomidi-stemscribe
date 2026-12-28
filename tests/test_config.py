"""Tests for the configuration dataclasses (M0)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from stemscribe import __version__
from stemscribe.config import (
    APP_NAME,
    DEFAULT_STEMS,
    DRUM_STEMS,
    Settings,
    VelocitySettings,
    slugify,
)
from stemscribe.export import dumps_meta, meta_payload
from stemscribe.rhythm import AnalysisResult

ROOT = Path(__file__).resolve().parents[1]


def test_velocity_defaults_match_plan() -> None:
    velocity = Settings().velocity
    assert (velocity.low_percentile, velocity.high_percentile) == (5.0, 95.0)
    assert (velocity.min_velocity, velocity.max_velocity) == (30, 127)


def test_velocity_rejects_inverted_percentiles() -> None:
    with pytest.raises(ValueError):
        VelocitySettings(low_percentile=95.0, high_percentile=5.0)


def test_velocity_rejects_bad_velocity_range() -> None:
    with pytest.raises(ValueError):
        VelocitySettings(min_velocity=127, max_velocity=30)


def test_default_stems_and_drum_pieces() -> None:
    assert DEFAULT_STEMS == ("drums", "bass", "other", "vocals")
    assert DRUM_STEMS == ("kick", "snare", "toms", "hihat", "cymbals")


def test_slugify_is_filesystem_safe() -> None:
    assert slugify("My Song (Live!)") == "my-song-live"
    assert slugify("  --  ") == "song"
    assert slugify("Кино — Группа крови") == "song"


def test_paths_are_derived_from_the_song_name() -> None:
    settings = Settings(out_dir=Path("/tmp/stemscribe-out"))
    song = Path("/music/Track 01.mp3")
    assert settings.song_dir(song) == Path("/tmp/stemscribe-out/track-01")
    assert settings.stems_dir(song).name == "stems"
    assert settings.meta_path(song).name == "meta.json"
    assert settings.cache_root() == Path("/tmp/stemscribe-out/.cache")


def test_with_overrides_returns_a_copy() -> None:
    base = Settings()
    changed = base.with_overrides(device="cpu", jobs=8)
    assert (changed.device, changed.jobs) == ("cpu", 8)
    assert (base.device, base.jobs) == ("auto", 1)


def test_validate_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        Settings(jobs=0).validate()
    with pytest.raises(ValueError):
        Settings(device="tpu").validate()
    with pytest.raises(ValueError):
        Settings(sample_rate=0).validate()


def test_from_cli_builds_settings() -> None:
    settings = Settings.from_cli(out=Path("res"), device="cpu", jobs=3, force=True)
    assert settings.out_dir == Path("res")
    assert (settings.device, settings.jobs, settings.force) == ("cpu", 3, True)


def test_meta_payload_is_pure_and_serialisable(tmp_path: Path) -> None:
    settings = Settings()
    payload = meta_payload(
        song=tmp_path / "song.mp3",
        analysis=AnalysisResult(bpm=128.0, duration=201.5),
        notes=[],
        settings=settings,
    )
    assert payload["app"]["name"] == APP_NAME
    assert payload["tempo"]["bpm"] == 128.0
    assert payload["tempo"]["time_signature"] == [4, 4]
    assert payload["notes"]["total"] == 0

    text = dumps_meta(payload)
    assert json.loads(text)["tempo"]["bpm"] == 128.0
    assert text.endswith("\n")


def test_version_matches_pyproject() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == __version__
    assert metadata["project"]["name"] == APP_NAME
