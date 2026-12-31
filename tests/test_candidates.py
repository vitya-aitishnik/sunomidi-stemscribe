"""Кандидатный проход: фильтр поддержки и включение флагом."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sunomidi_stemscribe.candidates import candidate_notes
from sunomidi_stemscribe.config import Settings

SR = 22050


def _clicks(tmp_path: Path) -> Path:
    """Файл с двумя щелчками: 0.10 и 0.60 — по ним понятно, что «поддержано»."""
    samples = np.zeros(int(1.0 * SR), dtype=np.float32)
    for start in (0.10, 0.60):
        index = int(start * SR)
        samples[index:index + 120] = 0.8
    path = tmp_path / "other.wav"
    sf.write(str(path), samples, SR)
    return path


def test_supported_short_note_is_kept(tmp_path: Path) -> None:
    path = _clicks(tmp_path)
    events = [(0.10, 0.13, 60, 0.9)]

    notes = candidate_notes(path, Settings(), predictor=lambda _p: events)

    assert len(notes) == 1
    assert notes[0].flags == ()


def test_unsupported_short_note_is_dropped(tmp_path: Path) -> None:
    path = _clicks(tmp_path)
    events = [(0.35, 0.37, 60, 0.9)]

    assert candidate_notes(path, Settings(), predictor=lambda _p: events) == []


def test_unsupported_long_note_survives_with_a_flag(tmp_path: Path) -> None:
    path = _clicks(tmp_path)
    events = [(0.35, 0.80, 60, 0.9)]

    notes = candidate_notes(path, Settings(), predictor=lambda _p: events)

    assert len(notes) == 1
    assert notes[0].flags == ("no_audio_support",)


def test_empty_answer_is_an_empty_list(tmp_path: Path) -> None:
    assert candidate_notes(_clicks(tmp_path), Settings(), predictor=lambda _p: []) == []


def test_the_flag_turns_the_pass_on() -> None:
    assert Settings().candidates.enabled is False
    assert Settings.from_cli(candidates=True).candidates.enabled is True


def test_candidates_ride_along_with_the_melodic_settings() -> None:
    settings = Settings()
    assert settings.candidates.onset_threshold < settings.melodic.onset_threshold
    assert settings.candidates.frame_threshold < settings.melodic.frame_threshold
