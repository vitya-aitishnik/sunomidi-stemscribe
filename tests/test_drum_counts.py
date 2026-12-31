"""Сводка барабанов считает ноты ADTOF по их GM-классам."""

from __future__ import annotations

from sunomidi_stemscribe.drums import DRUM_KINDS, drum_counts
from sunomidi_stemscribe.transcription import NoteEvent


def _note(pitch: int) -> NoteEvent:
    return NoteEvent(pitch=pitch, start=0.0, end=0.1, velocity=100, stem="drums")


def test_acoustic_bass_drum_counts_as_a_kick() -> None:
    counts = drum_counts([_note(35), _note(36), _note(35)])

    assert counts == {"kick": 3}


def test_pedal_hihat_counts_as_a_hihat() -> None:
    counts = drum_counts([_note(42), _note(44)])

    assert counts == {"hihat": 2}


def test_the_whole_adtof_kit_gets_russian_labels() -> None:
    counts = drum_counts([_note(35), _note(38), _note(42), _note(47), _note(49)])

    assert counts == {"kick": 1, "snare": 1, "hihat": 1, "mid_tom": 1, "crash": 1}
    assert DRUM_KINDS[35] == "kick" and DRUM_KINDS[44] == "hihat"


def test_an_unknown_note_still_gets_a_name_of_its_own() -> None:
    assert drum_counts([_note(60)]) == {"note60": 1}
