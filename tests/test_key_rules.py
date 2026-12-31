"""Лад: ручное переопределение, флаг для длинных чужих нот, счёт по стемам."""

from __future__ import annotations

import pytest

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.humanize import filter_by_key
from sunomidi_stemscribe.rhythm import KeyEstimate, parse_key
from sunomidi_stemscribe.transcription import NoteEvent

A_SHARP_MINOR = KeyEstimate(tonic="A#", mode="minor", confidence=0.9)


def _note(pitch: int, start: float, duration: float, velocity: int = 90) -> NoteEvent:
    return NoteEvent(pitch=pitch, start=start, end=start + duration, velocity=velocity,
                     stem="bass")


def test_parse_key_understands_the_three_usual_forms() -> None:
    assert parse_key("G#m") == KeyEstimate(tonic="G#", mode="minor", confidence=1.0)
    assert parse_key("Bb minor") == KeyEstimate(tonic="A#", mode="minor", confidence=1.0)
    assert parse_key("C") == KeyEstimate(tonic="C", mode="major", confidence=1.0)
    assert parse_key("F# major").mode == "major"


def test_parse_key_refuses_garbage() -> None:
    with pytest.raises(ValueError):
        parse_key("H dur")


def test_override_is_validated_and_stored() -> None:
    settings = Settings.from_cli(key_override="G#m")

    assert settings.key_override == "G#m"
    with pytest.raises(ValueError):
        Settings.from_cli(key_override="H#")


def test_short_out_of_key_note_is_dropped_in_smart_mode() -> None:
    notes = [_note(62, 1.0, 0.05)]  # D — вне A# минора

    report = filter_by_key(notes, mode="smart", unit_s=0.155, key=A_SHARP_MINOR)

    assert notes[0].rejected
    assert report.removed_total == 1
    assert not report.flagged


def test_long_out_of_key_note_stays_with_a_flag_in_smart_mode() -> None:
    notes = [_note(62, 1.0, 0.40)]  # длинная ре-педаль вне лада

    report = filter_by_key(notes, mode="smart", unit_s=0.155, key=A_SHARP_MINOR)

    assert not notes[0].rejected
    assert "out_of_key" in notes[0].flags
    assert report.flagged_total == 1
    assert report.per_stem_flagged == {"bass": 1}


def test_note_in_key_is_untouched() -> None:
    notes = [_note(58, 1.0, 0.2)]  # A# — тоника

    report = filter_by_key(notes, mode="smart", unit_s=0.155, key=A_SHARP_MINOR)

    assert not notes[0].rejected and notes[0].flags == ()
    assert report.removed_total == 0 and report.flagged_total == 0
