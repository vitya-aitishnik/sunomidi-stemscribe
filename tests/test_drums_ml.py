"""Барабаны через ADTOF: обвязка без загрузки сети (predictor подменяется)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.drums_ml import (
    DEFAULT_THRESHOLDS,
    adtof_available,
    parse_thresholds,
    transcribe_drums_ml,
)
from sunomidi_stemscribe.errors import TranscriptionError
from sunomidi_stemscribe.transcription import drum_engine

SR = 8000


def _stem(tmp_path: Path) -> Path:
    """Короткий wav с двумя ударами разной громкости: видно сдвиг и калибровку."""
    samples = np.zeros(int(1.0 * SR), dtype=np.float32)
    for start, level in ((0.10, 0.9), (0.60, 0.35)):
        index = int(start * SR)
        samples[index:index + 200] = level
    path = tmp_path / "drums.wav"
    sf.write(str(path), samples, SR)
    return path


def test_predictor_result_becomes_notes_with_the_configured_shift(tmp_path: Path) -> None:
    path = _stem(tmp_path)
    settings = Settings()
    events = [(0.10, 35), (0.10, 42), (0.60, 38)]

    notes = transcribe_drums_ml(
        path, settings, predictor=lambda _path, _device: events
    )

    shift = settings.drums.adtof_shift_s
    assert [note.pitch for note in notes] == [35, 42, 38]
    assert notes[0].start == pytest.approx(0.10 + shift)
    assert notes[2].start == pytest.approx(0.60 + shift)
    assert notes[0].end == pytest.approx(notes[0].start + settings.drums.adtof_note_s)


def test_velocities_are_calibrated_over_the_song(tmp_path: Path) -> None:
    path = _stem(tmp_path)
    settings = Settings()
    notes = transcribe_drums_ml(
        path, settings, predictor=lambda _path, _device: [(0.10, 35), (0.60, 38)]
    )
    low, high = settings.velocity.min_velocity, settings.velocity.max_velocity
    assert all(low <= note.velocity <= high for note in notes)
    assert len({note.velocity for note in notes}) > 1


def test_empty_answer_is_an_empty_track_not_an_error(tmp_path: Path) -> None:
    path = _stem(tmp_path)
    assert transcribe_drums_ml(path, Settings(), predictor=lambda _p, _d: []) == []


def test_broken_model_answer_is_a_transcription_error(tmp_path: Path) -> None:
    path = _stem(tmp_path)

    def boom(_path: Path, _device: str):
        raise RuntimeError("no CUDA device")

    with pytest.raises(TranscriptionError) as caught:
        transcribe_drums_ml(path, Settings(), predictor=boom)
    assert "no CUDA device" in str(caught.value)


def test_notes_are_sorted_and_stem_is_named(tmp_path: Path) -> None:
    path = _stem(tmp_path)
    notes = transcribe_drums_ml(
        path,
        Settings(),
        stem_name="drums",
        predictor=lambda _p, _d: [(0.60, 38), (0.10, 35)],
    )
    assert [note.pitch for note in notes] == [35, 38]
    assert all(note.stem == "drums" for note in notes)


def test_thresholds_accept_a_list_a_number_and_the_default() -> None:
    assert parse_thresholds("0.2,0.3") == [0.2, 0.3]
    assert parse_thresholds(0.25) == 0.25
    assert parse_thresholds("") == [float(part) for part in DEFAULT_THRESHOLDS.split(",")]


def test_thresholds_garbage_is_reported_with_the_expected_shape() -> None:
    with pytest.raises(TranscriptionError):
        parse_thresholds("0.2, abc")


def test_engine_choice_follows_the_setting_and_defaults_to_auto() -> None:
    import dataclasses

    base = Settings()
    assert base.drums.engine == "auto"
    assert drum_engine(base) in {"adtof", "classic"}

    classic = dataclasses.replace(base, drums=dataclasses.replace(base.drums, engine="classic"))
    assert drum_engine(classic) == "classic"

    adtof = dataclasses.replace(base, drums=dataclasses.replace(base.drums, engine="adtof"))
    assert drum_engine(adtof) == "adtof"


def test_availability_is_a_bool() -> None:
    assert isinstance(adtof_available(), bool)
