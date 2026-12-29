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
    HumanizeSettings,
    Settings,
    SplitWeights,
    VelocitySettings,
    slugify,
)
from stemscribe.export import dumps_meta, meta_payload
from stemscribe.humanize import SPLIT_FEATURES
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


# --- --split-duration -----------------------------------------------------------


def test_split_duration_is_off_by_default() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_duration == "off"
    assert humanize.split_duration_s(88.24) is None
    assert humanize.split_duration_name(88.24) == "off"


def test_split_duration_auto_is_one_and_a_half_sixteenths() -> None:
    """The line is drawn at a bit over a sixteenth, so a held chord is on one side."""
    auto = HumanizeSettings(split_duration="auto")

    assert auto.split_duration_s(96.77) == pytest.approx(0.2325, abs=0.001)  # unit 155 ms
    assert auto.split_duration_s(120.0) == pytest.approx(0.1875)             # unit 125 ms
    # Deliberately not scaled by the profile: slow hands do not move the chord line.
    slow = HumanizeSettings(split_duration="auto", play_speed="slow")
    assert slow.split_duration_s(96.77) == auto.split_duration_s(96.77)


def test_split_duration_auto_is_clamped_to_playable_milliseconds() -> None:
    auto = HumanizeSettings(split_duration="auto")

    assert auto.split_duration_s(240.0) == pytest.approx(0.120)  # 94 ms, clamped up
    assert auto.split_duration_s(30.0) == pytest.approx(0.600)   # 750 ms, clamped down


def test_split_duration_number_is_explicit_milliseconds() -> None:
    explicit = HumanizeSettings(split_duration="250")

    assert explicit.split_duration_s(96.77) == pytest.approx(0.250)
    assert explicit.split_duration_name(96.77) == "250"
    # The number is the owner's own line: it is not clamped the way ``auto`` is.
    assert HumanizeSettings(split_duration="80").split_duration_s(96.77) == pytest.approx(0.080)
    assert HumanizeSettings(split_duration=220).split_duration_s(96.77) == pytest.approx(0.220)


@pytest.mark.parametrize("value", ["loud", "", -5, 0, float("inf"), True])
def test_split_duration_rejects_a_bad_value(value: object) -> None:
    with pytest.raises(ValueError):
        HumanizeSettings(split_duration=value)  # type: ignore[arg-type]


def test_cli_builds_the_split_duration_setting() -> None:
    settings = Settings.from_cli(split_duration="auto")

    assert settings.humanize.split_duration == "auto"
    settings.validate()
    assert Settings.from_cli().humanize.split_duration == "off"


# --- --split-basis weights ------------------------------------------------------


def test_split_basis_is_off_by_default_and_carries_the_owner_weights() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_basis == "off"
    weights = humanize.split_weights
    # The owner's seven weights of 29.12.2026: the length axis stays the largest, the
    # new top-voice axis is second, the chord/overlap axis third.
    assert (weights.duration, weights.top_voice, weights.polyphony) == (
        0.30,
        0.25,
        0.15,
    )
    assert (weights.attack_harmony, weights.velocity) == (0.05, 0.10)
    assert (weights.register, weights.metrical_position) == (0.10, 0.05)
    assert sum(weights.as_dict().values()) == pytest.approx(1.0)
    assert list(weights.as_dict()) == list(SPLIT_FEATURES)


def test_the_harmony_window_is_half_a_sixteenth_and_clamped() -> None:
    humanize = HumanizeSettings()

    assert humanize.split_harmony_s(96.77) == pytest.approx(0.0775, abs=0.001)
    assert humanize.split_harmony_s(60.0) == pytest.approx(0.125)
    assert humanize.split_harmony_s(400.0) == pytest.approx(0.020)  # 18.75 → clamp up
    assert humanize.split_harmony_s(20.0) == pytest.approx(0.250)   # 375 → clamp down


def test_split_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitWeights(duration=0.5)


def test_a_negative_split_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="duration"):
        SplitWeights(duration=-0.1, polyphony=0.45)


def test_split_basis_rejects_a_typo_and_combining_it_with_split_duration() -> None:
    with pytest.raises(ValueError, match="split_basis"):
        HumanizeSettings(split_basis="weight")
    with pytest.raises(ValueError, match="mutually exclusive"):
        HumanizeSettings(split_basis="weights", split_duration="auto")


def test_the_k_selection_knobs_are_validated() -> None:
    with pytest.raises(ValueError, match="split_gap_min"):
        HumanizeSettings(split_gap_min=0.0)
    with pytest.raises(ValueError, match="split_group_share_min"):
        HumanizeSettings(split_group_share_min=1.0)
    with pytest.raises(ValueError, match="split_max_groups"):
        HumanizeSettings(split_max_groups=4)


def test_cli_builds_the_split_basis_setting() -> None:
    settings = Settings.from_cli(split_basis="weights")

    assert settings.humanize.split_basis == "weights"
    settings.validate()
    assert Settings.from_cli().humanize.split_basis == "off"


# --- --drop-short --------------------------------------------------------------


def test_drop_short_is_safe_by_default_and_its_threshold_is_a_share_of_the_unit() -> None:
    """The owner asked for ``safe`` by default: half a sixteenth, not a constant."""
    humanize = HumanizeSettings()

    assert humanize.drop_short == "safe"
    assert humanize.drop_short_threshold_s(96.77) == pytest.approx(0.0775, abs=0.0005)
    assert humanize.drop_short_threshold_s(96.77, "strict") == pytest.approx(0.155, abs=0.001)
    assert humanize.drop_short_threshold_s(96.77, "off") is None
    # A profile of the hands moves the minimum note, never the click line.
    slow = HumanizeSettings(play_speed=1.5)
    assert slow.drop_short_threshold_s(96.77) == pytest.approx(0.0775, abs=0.0005)


def test_drop_short_rejects_a_typo_and_an_inverted_pair_of_shares() -> None:
    with pytest.raises(ValueError, match="drop_short"):
        HumanizeSettings(drop_short="drop")
    with pytest.raises(ValueError, match="drop_short shares"):
        HumanizeSettings(drop_short_share_safe=1.0, drop_short_share_strict=0.5)


def test_cli_builds_the_drop_short_setting() -> None:
    assert Settings.from_cli(drop_short="strict").humanize.drop_short == "strict"
    assert Settings.from_cli(drop_short="off").humanize.drop_short == "off"
    settings = Settings.from_cli()
    settings.validate()
    assert settings.humanize.drop_short == "safe"
