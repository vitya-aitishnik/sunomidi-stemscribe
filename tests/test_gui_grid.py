"""Сетка, привязка по зуму и правка нот без Qt: чистая арифметика окна."""

from __future__ import annotations

from dataclasses import dataclass

from sunomidi_stemscribe.gui import editing, grid


@dataclass
class FakeNote:
    stem: str = "bass"
    pitch: int = 40
    start: float = 0.0
    end: float = 1.0
    velocity: int = 100
    selected: bool = False
    hidden: bool = False


def test_beat_is_60_over_bpm_and_default_is_120() -> None:
    assert grid.beat_seconds(120) == 0.5
    assert grid.beat_seconds(60) == 1.0
    assert grid.beat_seconds(None) == 0.5
    assert grid.beat_seconds(0) == 0.5
    assert grid.beat_seconds(-5) == 0.5


def test_snap_steps_follow_denominators() -> None:
    assert grid.snap_seconds(60, 4) == 1.0
    assert grid.snap_seconds(60, 8) == 0.5
    assert grid.snap_seconds(60, 16) == 0.25
    assert grid.snap_seconds(60, 32) == 0.125
    assert grid.snap_seconds(120, 16) == 0.125


def test_zoom_denominator_thresholds() -> None:
    assert grid.denominator_for_zoom(5) == 4
    assert grid.denominator_for_zoom(24) == 8
    assert grid.denominator_for_zoom(48) == 16
    assert grid.denominator_for_zoom(96) == 32
    assert grid.denominator_for_zoom(500) == 32


def test_snap_value_floor_and_ceil() -> None:
    assert grid.snap_value(0.24, 0.25) == 0.25
    assert grid.snap_value(0.11, 0.25) == 0.0
    assert grid.snap_floor(0.26, 0.25) == 0.25
    assert grid.snap_ceil(0.26, 0.25) == 0.5
    assert grid.snap_ceil(0.5, 0.25) == 0.5
    assert grid.snap_value(-1.0, 0.0) == 0.0


def test_split_note_keeps_flags_and_total_length() -> None:
    note = FakeNote(start=1.0, end=3.0, velocity=77, selected=True)
    parts = editing.split_note(note, 2.0)
    assert parts is not None
    left, right = parts
    assert (left.start, left.end) == (1.0, 2.0)
    assert (right.start, right.end) == (2.0, 3.0)
    assert left.velocity == right.velocity == 77
    assert left.selected is right.selected is True
    assert left is not note and right is not note
    assert note.end == 3.0, "исходная нота не меняется"


def test_split_note_clamps_cut_inside_and_refuses_tiny_notes() -> None:
    note = FakeNote(start=0.0, end=1.0)
    parts = editing.split_note(note, 0.001)
    assert parts is not None
    assert parts[0].end == grid.MIN_NOTE_LENGTH
    assert editing.split_note(FakeNote(start=0.0, end=0.015), 0.005) is None


def test_resize_note_snaps_and_respects_minimum() -> None:
    note = FakeNote(start=1.0, end=2.0)
    resized = editing.resize_note(note, 2.12, step=0.25)
    assert resized.end == 2.0
    shorter = editing.resize_note(note, 0.5, step=0.0)
    assert shorter.end == 1.0 + grid.MIN_NOTE_LENGTH
    bounded = editing.resize_note(note, 99.0, step=0.0, duration=8.0)
    assert bounded.end == 8.0


def test_move_note_snaps_and_stays_inside_song() -> None:
    note = FakeNote(start=1.0, end=2.5)
    moved = editing.move_note(note, 3.1, step=0.25)
    assert moved.start == 3.0
    assert moved.end == 4.5, "длина сохраняется"
    clamped = editing.move_note(note, 100.0, step=0.0, duration=5.0)
    assert clamped.end == 5.0
    assert clamped.start == 5.0 - 1.5
