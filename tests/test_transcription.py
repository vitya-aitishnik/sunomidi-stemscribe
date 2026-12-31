"""Tests for the transcription dispatch and the empty-stem gate (M4).

The 6-source model always returns ``guitar`` and ``piano``; a mix without a
piano gets a ``piano`` source of digital silence, and transcribing it costs a
full basic-pitch pass for a track that would end up empty.  These tests drive
the gate with *real* wav files (a sine of a known amplitude, so the RMS and the
peak are known numbers) and a fake predictor, so no model is loaded — the
measurement is the part worth checking against real audio.

The gate is a rule "for any stem", so the drum stem is checked too: an empty
``drums`` stem must not reach the onset classifier.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sunomidi_stemscribe import drums, transcription
from sunomidi_stemscribe.config import Settings, StemGateSettings
from sunomidi_stemscribe.errors import TranscriptionError
from sunomidi_stemscribe.separation import SeparationResult, Stem
from sunomidi_stemscribe.transcription import (
    SILENCE_DB,
    StemLevel,
    TranscriptionResult,
    empty_stem_reason,
    is_empty_stem,
    measure_stem,
    transcribe_stems,
)

SR = 8000


def write_wav(path: Path, amplitude: float, *, seconds: float = 0.25,
              frequency: float = 220.0) -> Path:
    """Write a sine of ``amplitude`` (a known RMS of ``amplitude / sqrt(2)``)."""
    numpy = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")
    time_axis = numpy.arange(int(SR * seconds)) / SR
    samples = (amplitude * numpy.sin(2.0 * numpy.pi * frequency * time_axis)).astype("float32")
    soundfile.write(str(path), samples, SR)
    return path


def separation(*stems: Stem) -> SeparationResult:
    """A separation result holding exactly ``stems``."""
    return SeparationResult(song=Path("song.mp3"), stems=list(stems))


# --- measuring a stem ----------------------------------------------------------


def test_measure_stem_reports_rms_and_peak_of_a_sine(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "bass.wav", 0.5)

    level = measure_stem(path)

    assert level is not None
    assert level.peak == pytest.approx(0.5, abs=1e-3)
    # RMS of a sine of amplitude 0.5 is 0.5/sqrt(2) = -9.03 dBFS.
    assert level.rms_db == pytest.approx(-9.03, abs=0.02)


def test_measure_stem_floors_digital_silence(tmp_path: Path) -> None:
    """``log10(0)`` is not JSON; a silent file is reported at the floor."""
    numpy = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / "piano.wav"
    soundfile.write(str(path), numpy.zeros(SR // 4, dtype="float32"), SR)

    level = measure_stem(path)

    assert level == StemLevel(rms_db=SILENCE_DB, peak=0.0)
    assert math.isfinite(level.rms_db)


@pytest.mark.parametrize("path", [None, Path("nope.wav")])
def test_measure_stem_returns_none_when_it_cannot_read(path: Path | None) -> None:
    """``None`` is "not measured", never "empty": the transcriber still runs."""
    assert measure_stem(path) is None


# --- the thresholds ------------------------------------------------------------


def test_gate_defaults_are_the_plan_thresholds() -> None:
    gate = StemGateSettings()

    assert gate.min_rms_db == -45.0
    assert gate.min_peak == 0.02


@pytest.mark.parametrize(
    "changes",
    [{"min_rms_db": 3.0}, {"min_peak": 0.0}, {"min_peak": 1.5}],
)
def test_gate_rejects_impossible_thresholds(changes: dict) -> None:
    with pytest.raises(ValueError):
        StemGateSettings(**changes)


@pytest.mark.parametrize(
    ("rms_db", "peak", "empty"),
    [
        (-56.1, 0.065, True),   # the measured piano source of track2
        (-20.0, 0.010, True),   # loud enough on average, never actually played
        (-60.0, 0.500, True),   # one click: peak high, RMS gone
        (-20.0, 0.580, False),  # the guitar source of track2
        (-45.0, 0.020, False),  # exactly on both floors: still transcribed
    ],
)
def test_is_empty_stem_needs_only_one_floor(rms_db: float, peak: float, empty: bool) -> None:
    assert is_empty_stem(StemLevel(rms_db=rms_db, peak=peak), StemGateSettings()) is empty


def test_empty_stem_reason_names_the_numbers() -> None:
    reason = empty_stem_reason(StemLevel(rms_db=-56.1, peak=0.065))

    assert reason == "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен"


# --- dispatch -----------------------------------------------------------------


def test_transcribe_stems_skips_an_empty_piano_and_keeps_the_guitar(
    tmp_path: Path,
) -> None:
    """The 6-source case: guitar is a real stem, an empty piano costs nothing."""
    calls: list[str] = []

    def predictor(path: Path) -> list[tuple[float, float, int, float]]:
        calls.append(Path(path).name)
        return [(0.0, 0.3, 60, 0.5)]

    result = transcribe_stems(
        separation(
            Stem(name="bass", path=write_wav(tmp_path / "bass.wav", 0.3)),
            Stem(name="other", path=write_wav(tmp_path / "other.wav", 0.3)),
            Stem(name="guitar", path=write_wav(tmp_path / "guitar.wav", 0.25)),
            Stem(name="piano", path=write_wav(tmp_path / "piano.wav", 0.0005)),
            Stem(name="vocals", path=write_wav(tmp_path / "vocals.wav", 0.3)),
        ),
        Settings(),
        predictor=predictor,
    )

    assert result.counts() == {"bass": 1, "other": 1, "guitar": 1}
    assert result.models["guitar"] == transcription.MELODIC_MODEL
    # The piano was skipped before the model ran; the vocals were never read.
    assert calls == ["bass.wav", "other.wav", "guitar.wav"]
    assert result.skipped["piano"].startswith("стем пуст (RMS ")
    assert result.skipped["piano"].endswith(", пропущен")
    assert result.levels["piano"].peak < 0.02
    assert result.skipped["vocals"] == transcription.VOCALS_SKIPPED_REASON
    assert "vocals" not in result.levels
    assert "piano" not in result.models


def test_transcribe_stems_reads_a_quiet_but_real_stem(tmp_path: Path) -> None:
    """-20 dB / peak 0.02 is quiet, not empty: the guitar must still be read."""
    result = transcribe_stems(
        separation(Stem(name="guitar", path=write_wav(tmp_path / "guitar.wav", 0.02))),
        Settings(),
        predictor=lambda path: [(0.0, 0.2, 55, 0.4)],
    )

    assert result.skipped == {}
    assert result.counts() == {"guitar": 1}


def test_the_gate_covers_the_drum_stem_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty drum stem must not pay for onset detection either."""
    monkeypatch.setattr(
        drums, "transcribe_drums", lambda *a, **k: pytest.fail("empty stem reached M3")
    )

    result = transcribe_stems(
        separation(Stem(name="drums", path=write_wav(tmp_path / "drums.wav", 0.0005))),
        Settings(),
    )

    assert result.skipped["drums"].startswith("стем пуст")
    assert result.counts() == {}


def test_an_unreadable_stem_fails_instead_of_being_called_empty(tmp_path: Path) -> None:
    """A broken wav cannot be judged empty: the failure keeps its own hint."""
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF" + bytes(64))

    def predictor(path: Path) -> list[tuple[float, float, int, float]]:
        raise TranscriptionError(f"basic-pitch не смог прочитать {Path(path).name}")

    result = transcribe_stems(
        separation(Stem(name="guitar", path=broken)), Settings(), predictor=predictor
    )

    assert "guitar" not in result.skipped
    assert "не смог прочитать" in result.failed["guitar"]


def test_a_stem_without_audio_fails_as_before() -> None:
    """Stem(path=None) is M1's placeholder, not an empty stem."""
    result = transcribe_stems(separation(Stem(name="bass")), Settings())

    assert result.skipped == {} and "bass" in result.failed


# --- the sidecar block ---------------------------------------------------------


def test_skipped_payload_carries_the_reason_and_the_level() -> None:
    result = TranscriptionResult(
        skipped={"piano": "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен",
                 "vocals": transcription.VOCALS_SKIPPED_REASON},
        levels={"piano": StemLevel(rms_db=-56.123, peak=0.0654)},
    )

    assert result.skipped_payload() == {
        "piano": {
            "reason": "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен",
            "rms_db": -56.12,
            "peak": 0.0654,
        },
        "vocals": {"reason": transcription.VOCALS_SKIPPED_REASON},
    }
