"""Порог вибрато настраивается: флаги доезжают до настроек и до политик."""

from __future__ import annotations

import pytest

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.humanize import drop_vibrato_splinters
from sunomidi_stemscribe.transcription import NoteEvent


def _note(pitch: int, start: float, end: float) -> NoteEvent:
    return NoteEvent(pitch=pitch, start=start, end=end, velocity=100, stem="guitar")


def test_ratio_is_a_command_line_parameter() -> None:
    strict = Settings.from_cli(vibrato_ratio=3.0)
    loose = Settings.from_cli(vibrato_ratio=1.5)

    assert strict.humanize.vibrato_ratio == 3.0
    assert loose.humanize.vibrato_ratio == 1.5


def test_overlap_and_length_are_parameters_too() -> None:
    settings = Settings.from_cli(vibrato_overlap=0.8, vibrato_max_short_ms=150.0)

    assert settings.humanize.vibrato_overlap_share == 0.8
    assert settings.humanize.vibrato_max_short_s == pytest.approx(0.15)


def test_turning_the_rule_off_wins_over_the_guitar_policy() -> None:
    settings = Settings.from_cli(vibrato_filter="off")

    assert settings.humanize.vibrato_filter is False
    assert "vibrato_filter" in settings.stem_policies.overrides
    resolved = settings.stem_policies.resolve("guitar", settings.humanize)
    assert resolved.settings.vibrato_filter is False


def test_a_stricter_ratio_keeps_a_short_splinter() -> None:
    host = _note(58, 6.67, 8.03)
    splinter = _note(59, 7.48, 7.68)   # вдвое короче не хватает: 6.8 против 3.0

    strict = drop_vibrato_splinters([host, splinter], ratio=7.5)
    loose = drop_vibrato_splinters([_note(58, 6.67, 8.03), _note(59, 7.48, 7.68)], ratio=2.0)

    assert strict.removed_total == 0
    assert loose.removed_total == 1
