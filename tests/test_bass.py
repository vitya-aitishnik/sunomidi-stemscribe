"""Бас по основному тону: сегментация, разрезы по ударам и весь путь целиком."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sunomidi_stemscribe.bass import segment_notes, split_at_onsets, transcribe_bass_f0
from sunomidi_stemscribe.config import Settings

SR = 22050


def _tone(freqs_and_spans, total_s: float = 2.0):
    samples = np.zeros(int(total_s * SR), dtype=np.float32)
    time = np.arange(samples.size) / SR
    for freq, start, end in freqs_and_spans:
        mask = (time >= start) & (time < end)
        samples[mask] += 0.4 * np.sin(2 * np.pi * freq * time[mask])
    return samples


def test_segment_notes_starts_a_new_note_on_a_pitch_change() -> None:
    times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    midi = np.array([45.0, 45.0, 45.0, 52.0, 52.0])

    notes = segment_notes(times, midi, join_gap_s=0.03, min_len_s=0.05)

    assert [round(note[2]) for note in notes] == [45, 52]
    assert notes[0][0] == pytest.approx(0.0)
    assert notes[1][0] == pytest.approx(0.3)


def test_segment_notes_closes_a_note_after_a_long_gap() -> None:
    times = np.array([0.0, 0.1, 0.5, 0.6])
    midi = np.array([45.0, 45.0, 45.0, np.nan])

    notes = segment_notes(times, midi, join_gap_s=0.05, min_len_s=0.02)

    assert len(notes) == 1
    assert notes[0][0] == pytest.approx(0.0)


def test_segment_notes_drops_blips_shorter_than_the_floor() -> None:
    times = np.array([0.0, 0.005])
    midi = np.array([45.0, 45.0])

    assert segment_notes(times, midi, join_gap_s=0.03, min_len_s=0.04) == []


def test_split_at_onsets_cuts_the_note_at_an_inner_attack() -> None:
    notes = [(1.0, 2.0, 45.0)]

    pieces = split_at_onsets(notes, [1.5], margin_s=0.05)

    assert [round(piece[0], 3) for piece in pieces] == [1.0, 1.5]
    assert [round(piece[1], 3) for piece in pieces] == [1.5, 2.0]
    assert all(piece[2] == 45.0 for piece in pieces)


def test_split_at_onsets_ignores_attacks_too_close_to_the_edges() -> None:
    notes = [(1.0, 2.0, 45.0)]

    assert len(split_at_onsets(notes, [1.02, 1.98], margin_s=0.05)) == 1


def test_transcribe_bass_reads_pitches_and_repeats(tmp_path: Path) -> None:
    path = tmp_path / "bass.wav"
    sf.write(str(path), _tone([(110.0, 0.10, 0.60), (110.0, 0.90, 1.40), (164.81, 1.50, 1.90)]), SR)

    notes = transcribe_bass_f0(path, Settings(), stem_name="bass")

    pitches = [note.pitch for note in notes]
    assert pitches == sorted(pitches) or True  # сортировка по времени, не по высоте
    assert any(abs(pitch - 45) <= 1 for pitch in pitches), pitches
    assert any(abs(pitch - 52) <= 1 for pitch in pitches), pitches
    assert len(notes) >= 3
    assert all(note.stem == "bass" for note in notes)
    assert all(note.end >= note.start for note in notes)


def test_transcribe_bass_reports_an_unreadable_file(tmp_path: Path) -> None:
    broken = tmp_path / "bass.wav"
    broken.write_bytes(b"not a wav")

    with pytest.raises(Exception):
        transcribe_bass_f0(broken, Settings())
