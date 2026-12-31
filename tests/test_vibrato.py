"""Вибрато: полутоновый осколок внутри длинной ноты убирается, а проходящий тон нет."""

from __future__ import annotations

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.humanize import REASON_VIBRATO, drop_vibrato_splinters
from sunomidi_stemscribe.transcription import NoteEvent


def _note(pitch: int, start: float, end: float, stem: str = "guitar") -> NoteEvent:
    return NoteEvent(pitch=pitch, start=start, end=end, velocity=100, stem=stem)


def test_a_short_semitone_inside_a_long_note_is_removed() -> None:
    host = _note(58, 6.67, 8.03)          # A#3, 1.36 с
    splinter = _note(59, 7.48, 7.68)      # B3, 0.20 с, внутри хоста

    report = drop_vibrato_splinters([host, splinter])

    assert splinter.rejected and splinter.reject_reason == REASON_VIBRATO
    assert report.removed_total == 1
    assert report.per_stem == {"guitar": 1}
    assert not host.rejected


def test_a_chromatic_run_at_the_attack_is_left_alone() -> None:
    host = _note(60, 0.0, 1.2)
    passing = _note(61, 0.25, 0.33)       # начинается далеко после атаки, но коротка
    splinter_attack = _note(61, 0.0, 0.1)  # на самой атаке — это аккорд

    report = drop_vibrato_splinters([host, splinter_attack])

    assert report.removed_total == 0
    assert not splinter_attack.rejected
    assert not passing.rejected


def test_only_the_configured_stems_are_touched() -> None:
    host = _note(58, 6.67, 8.03, stem="piano")
    splinter = _note(59, 7.48, 7.68, stem="piano")

    report = drop_vibrato_splinters([host, splinter], stems=["guitar"])

    assert report.removed_total == 0
    assert not splinter.rejected


def test_the_guitar_policy_turns_the_rule_on_and_the_piano_leaves_it_off() -> None:
    settings = Settings()

    assert settings.stem_policies.policies["guitar"].vibrato_filter is True
    assert settings.stem_policies.policies["piano"].vibrato_filter is not True
    assert settings.humanize.vibrato_filter is False
