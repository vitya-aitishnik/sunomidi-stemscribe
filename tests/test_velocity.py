"""Tests for M5 — velocity calibration, duplicate resolver, harmonic filter.

No model runs here: the stems are sine waves generated with numpy, so every
number in this file is arithmetic we can predict.  That is the point — the stage
is about measuring energy and comparing it, and a synthetic tone gives an exact
answer to compare against.  The one pipeline test writes real wav files with
soundfile and reads them back through librosa, which is the same path the
production run takes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sunomidi_stemscribe import pipeline as pipeline_module
from sunomidi_stemscribe.cli import EXIT_OK, main
from sunomidi_stemscribe.config import ConflictSettings, Settings, VelocitySettings
from sunomidi_stemscribe.pipeline import Pipeline, RefineRunReport
from sunomidi_stemscribe.separation import SeparationResult, Stem
from sunomidi_stemscribe.transcription import NoteEvent, TranscriptionResult
from sunomidi_stemscribe.velocity import (
    FLAG_AMBIGUOUS_DUPLICATE,
    FLAG_LOW_CONFIDENCE,
    REASON_DUPLICATE,
    REASON_HARMONIC,
    REASON_WEAK_IN_STEM,
    apply_velocity_calibration,
    assign_confidence,
    band_energy_db,
    build_curve,
    build_stem_curves,
    filter_harmonics,
    measure_attack_energy,
    note_frequency,
    overlap_ratio,
    refine_notes,
    refine_stats,
    reject_weak_stem_notes,
    resolve_conflicts,
    stem_paths,
    velocity_from_percentiles,
)

SAMPLE_RATE = 22_050


@pytest.fixture
def song(tmp_path: Path) -> Path:
    """A file the pipeline will accept as input; nothing decodes it here."""
    path = tmp_path / "sample.mp3"
    path.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")
    return path


# --- helpers ------------------------------------------------------------------


def note(
    pitch: int,
    start: float,
    end: float,
    *,
    stem: str = "bass",
    velocity: int = 90,
    confidence: float = 1.0,
    amplitude: float = 0.5,
    rejected: bool = False,
    reason: str = "",
    energy_db: float | None = None,
) -> NoteEvent:
    """One note event with the defaults every test starts from."""
    return NoteEvent(
        pitch=pitch,
        start=start,
        end=end,
        velocity=velocity,
        confidence=confidence,
        stem=stem,
        rejected=rejected,
        reject_reason=reason,
        amplitude=amplitude,
        energy_db=energy_db,
    )


def tone(freq: float, seconds: float, amplitude: float = 0.5, *, sample_rate: int = SAMPLE_RATE):
    """A pure sine of ``seconds`` length."""
    times = np.arange(int(round(seconds * sample_rate))) / sample_rate
    return amplitude * np.sin(2.0 * np.pi * freq * times)


def stem_audio(*events: tuple[float, float, int, float], seconds: float = 3.0) -> np.ndarray:
    """A stem built from ``(frequency, start, end, amplitude)`` tones."""
    samples = np.zeros(int(round(seconds * SAMPLE_RATE)), dtype=float)
    for freq, start, end, amplitude in events:
        piece = tone(freq, end - start, amplitude)
        first = int(round(start * SAMPLE_RATE))
        samples[first : first + piece.size] += piece
    return samples


def audio_map(**stems: np.ndarray) -> dict[str, tuple[np.ndarray, int]]:
    """``{stem: (samples, sample_rate)}`` as the resolver expects it."""
    return {name: (samples, SAMPLE_RATE) for name, samples in stems.items()}


def accepted(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Notes that survived every rule."""
    return [item for item in notes if not item.rejected]


# --- band measurement ---------------------------------------------------------


def test_note_frequency_of_a4_is_440() -> None:
    assert note_frequency(69) == pytest.approx(440.0)
    assert note_frequency(45) == pytest.approx(110.0)


def test_band_energy_of_a_tone_matches_its_amplitude_order() -> None:
    """0.5 vs 0.05 amplitude is 20 dB, and the measurement has to show it."""
    loud = stem_audio((110.0, 1.0, 1.4, 0.5))
    quiet = stem_audio((110.0, 1.0, 1.4, 0.05))

    loud_db = band_energy_db(loud, SAMPLE_RATE, note(45, 1.0, 1.4), VelocitySettings())
    quiet_db = band_energy_db(quiet, SAMPLE_RATE, note(45, 1.0, 1.4), VelocitySettings())

    assert loud_db is not None and quiet_db is not None
    assert loud_db - quiet_db == pytest.approx(20.0, abs=1.0)


def test_band_energy_ignores_the_octave_above() -> None:
    """The band is narrow on purpose: a 110 Hz tone must not read as a 220 Hz note."""
    samples = stem_audio((110.0, 1.0, 1.4, 0.5))

    fundamental = band_energy_db(samples, SAMPLE_RATE, note(45, 1.0, 1.4), VelocitySettings())
    octave = band_energy_db(samples, SAMPLE_RATE, note(57, 1.0, 1.4), VelocitySettings())

    assert fundamental is not None and octave is not None
    assert fundamental - octave > 30.0


def test_measure_attack_energy_skips_percussion_and_missing_stems() -> None:
    audio = audio_map(bass=stem_audio((110.0, 1.0, 1.4, 0.4)))
    notes = [
        note(45, 1.0, 1.4, stem="bass"),
        note(36, 1.0, 1.1, stem="drums"),
        note(45, 2.0, 2.4, stem="other"),
    ]

    energies = measure_attack_energy(notes, Settings(), audio=audio)

    assert energies[0] is not None
    assert notes[0].energy_db == pytest.approx(energies[0])
    assert energies[1] is None and notes[1].energy_db is None
    assert energies[2] is None


def test_measure_attack_energy_reads_a_wav_file(tmp_path: Path) -> None:
    """The production path: wav on disk, read through librosa."""
    import soundfile

    path = tmp_path / "bass.wav"
    soundfile.write(str(path), stem_audio((110.0, 0.5, 1.0, 0.5)), SAMPLE_RATE)
    notes = [note(45, 0.5, 1.0, stem="bass")]

    measure_attack_energy(notes, Settings(), stems={"bass": path})

    assert notes[0].energy_db is not None
    assert notes[0].energy_db > -40.0


# --- velocity curve -----------------------------------------------------------


def test_percentile_velocity_maps_p5_to_min_and_p95_to_max() -> None:
    energies = [-60.0, -55.0, -50.0, -45.0, -40.0, -35.0, -30.0, -25.0, -22.0, -20.0]

    velocities = velocity_from_percentiles(energies, VelocitySettings())

    assert velocities[0] == 30
    assert velocities[-1] == 127
    assert velocities == sorted(velocities)


def test_gamma_below_one_lifts_quiet_notes_above_one_pushes_them_down() -> None:
    energies = [-60.0, -40.0, -20.0]
    linear = velocity_from_percentiles(energies, VelocitySettings(gamma=1.0))
    lifted = velocity_from_percentiles(energies, VelocitySettings(gamma=0.5))
    pushed = velocity_from_percentiles(energies, VelocitySettings(gamma=2.0))

    assert linear == [30, 78, 127]
    assert lifted[1] > linear[1]
    assert pushed[1] < linear[1]
    assert lifted[0] == pushed[0] == 30
    assert lifted[-1] == pushed[-1] == 127


def test_curve_of_flat_energies_falls_back_to_the_default_velocity() -> None:
    curve = build_curve([-40.0, -40.0, -40.0], VelocitySettings())

    assert curve.velocity_for(-40.0) == 90


def test_curve_of_no_energies_falls_back_too() -> None:
    assert build_curve([], VelocitySettings()).velocity_for(-40.0) == 90


def test_per_stem_curves_are_independent() -> None:
    """A loud bass stem must not push the guitar stem to 30."""
    notes = [
        note(40, 0.0, 0.5, stem="bass", energy_db=-10.0),
        note(45, 0.5, 1.0, stem="bass", energy_db=-20.0),
        note(45, 0.0, 0.5, stem="bass", energy_db=-30.0),
        note(60, 0.0, 0.5, stem="other", energy_db=-70.0),
        note(64, 0.5, 1.0, stem="other", energy_db=-75.0),
        note(67, 1.0, 1.5, stem="other", energy_db=-80.0),
    ]

    curves = build_stem_curves(notes, Settings())

    assert set(curves) == {"bass", "other"}
    assert curves["bass"].low_energy > curves["other"].high_energy


def test_apply_velocity_calibration_rewrites_from_measured_energy() -> None:
    audio = audio_map(bass=stem_audio((110.0, 1.0, 1.4, 0.5), (110.0, 2.0, 2.4, 0.05)))
    notes = [note(45, 1.0, 1.4, stem="bass"), note(45, 2.0, 2.4, stem="bass")]

    apply_velocity_calibration(notes, Settings(), audio=audio)

    assert notes[0].velocity == 127      # p95 of the pair
    assert notes[1].velocity == 30       # p5 of the pair
    assert notes[0].energy_db is not None


def test_apply_velocity_calibration_leaves_percussion_and_debris_alone() -> None:
    audio = audio_map(bass=stem_audio((110.0, 1.0, 1.4, 0.5)))
    drum = note(36, 0.0, 0.1, stem="drums", velocity=111)
    debris = note(45, 1.0, 1.4, stem="bass", velocity=77, rejected=True, reason="short")

    apply_velocity_calibration([drum, debris], Settings(), audio=audio)

    assert drum.velocity == 111
    assert debris.velocity == 77


# --- notes the stem does not contain ----------------------------------------


def test_a_note_without_energy_in_its_stem_is_rejected() -> None:
    audio = audio_map(bass=stem_audio((110.0, 1.0, 1.4, 0.5)))
    real = note(45, 1.0, 1.4, stem="bass")
    invented = note(45, 2.2, 2.6, stem="bass")

    reject_weak_stem_notes([real, invented], Settings(), audio=audio)

    assert real.rejected is False
    assert invented.rejected is True
    assert invented.reject_reason == REASON_WEAK_IN_STEM


def test_the_floor_is_relative_to_the_stem() -> None:
    """A quiet stem keeps its notes: the floor is 40 dB below that stem's p95."""
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.4, 0.5)),
        other=stem_audio((110.0, 1.0, 1.4, 0.01)),
    )
    loud = note(45, 1.0, 1.4, stem="bass")
    quiet = note(45, 1.0, 1.4, stem="other")

    reject_weak_stem_notes([loud, quiet], Settings(), audio=audio)

    assert loud.rejected is False
    assert quiet.rejected is False


def test_percussion_is_exempt_from_the_floor_test() -> None:
    hit = note(36, 1.0, 1.1, stem="drums")

    reject_weak_stem_notes([hit], Settings(), audio=audio_map())

    assert hit.rejected is False


# --- duplicates ---------------------------------------------------------------


def test_overlap_ratio_is_measured_against_the_shorter_note() -> None:
    left = note(40, 1.0, 2.0)
    right = note(40, 1.0, 1.5)

    assert overlap_ratio(left, right) == pytest.approx(1.0)
    assert overlap_ratio(note(40, 1.0, 2.0), note(40, 2.5, 3.0)) == 0.0


def test_duplicate_is_dropped_where_the_band_energy_is_higher() -> None:
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.6, 0.5)),
        other=stem_audio((110.0, 1.0, 1.6, 0.15)),
    )
    bass = note(45, 1.0, 1.5, stem="bass")
    other = note(45, 1.02, 1.52, stem="other")

    resolve_conflicts([bass, other], Settings(), audio=audio)

    assert bass.rejected is False
    assert other.rejected is True
    assert other.reject_reason == f"{REASON_DUPLICATE}bass"
    assert bass.duplicate_margin_db is not None and bass.duplicate_margin_db >= 3.0


def test_close_energies_keep_both_notes_and_flag_them() -> None:
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.6, 0.5)),
        other=stem_audio((110.0, 1.0, 1.6, 0.48)),
    )
    bass = note(45, 1.0, 1.5, stem="bass")
    other = note(45, 1.0, 1.5, stem="other")

    resolve_conflicts([bass, other], Settings(), audio=audio)

    assert accepted([bass, other]) == [bass, other]
    assert FLAG_AMBIGUOUS_DUPLICATE in bass.flags
    assert FLAG_AMBIGUOUS_DUPLICATE in other.flags
    assert bass.confidence == pytest.approx(0.40)


def test_notes_that_barely_overlap_are_not_duplicates() -> None:
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.8, 0.5)),
        other=stem_audio((110.0, 1.3, 1.9, 0.1)),
    )
    bass = note(45, 1.0, 1.5, stem="bass")
    other = note(45, 1.3, 1.7, stem="other")

    resolve_conflicts([bass, other], Settings(), audio=audio)

    assert accepted([bass, other]) == [bass, other]
    assert other.reject_reason == ""


def test_percussion_is_never_compared_with_a_melodic_stem() -> None:
    """GM kick 36 and a bass C1 share a MIDI number and nothing else."""
    audio = audio_map(bass=stem_audio((65.41, 1.0, 1.4, 0.5)))
    kick = note(36, 1.0, 1.1, stem="drums")
    bass = note(36, 1.0, 1.4, stem="bass")

    resolve_conflicts([kick, bass], Settings(), audio=audio)

    assert kick.rejected is False
    assert bass.rejected is False


def test_without_audio_the_resolver_does_not_guess() -> None:
    bass = note(45, 1.0, 1.5, stem="bass")
    other = note(45, 1.0, 1.5, stem="other")

    resolve_conflicts([bass, other], Settings())

    assert accepted([bass, other]) == [bass, other]
    assert FLAG_AMBIGUOUS_DUPLICATE in other.flags


def test_resolver_can_be_configured_to_ignore_small_overlaps() -> None:
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.8, 0.5)),
        other=stem_audio((110.0, 1.3, 1.9, 0.1)),
    )
    bass = note(45, 1.0, 1.5, stem="bass")
    other = note(45, 1.3, 1.7, stem="other")

    resolve_conflicts(
        [bass, other], Settings(), conflicts=ConflictSettings(overlap_ratio=0.4), audio=audio
    )

    assert other.rejected is True


# --- harmonics ----------------------------------------------------------------


def test_harmonic_ghost_is_dropped_in_favour_of_its_fundamental() -> None:
    audio = audio_map(other=stem_audio((82.41, 1.0, 1.6, 0.6), (164.81, 1.0, 1.6, 0.07)))
    fundamental = note(40, 1.0, 1.5, stem="other")
    ghost = note(52, 1.0, 1.5, stem="other")

    filter_harmonics([fundamental, ghost], Settings(), audio=audio)

    assert fundamental.rejected is False
    assert ghost.rejected is True
    assert ghost.reject_reason == f"{REASON_HARMONIC}40"
    assert ghost.harmonic_ratio >= 0.6


def test_a_played_octave_survives_because_both_notes_are_loud() -> None:
    """The ghost test wants a 6 dB lead; a real octave is within a few dB."""
    audio = audio_map(other=stem_audio((196.0, 1.0, 1.6, 0.30), (392.0, 1.0, 1.6, 0.28)))
    low = note(55, 1.0, 1.5, stem="other")
    high = note(67, 1.0, 1.5, stem="other")

    filter_harmonics([low, high], Settings(), audio=audio)

    assert accepted([low, high]) == [low, high]
    assert high.harmonic_ratio > 0.0        # measured, but the margin says "real"


def test_a_note_whose_subharmonic_starts_later_is_kept() -> None:
    audio = audio_map(other=stem_audio((82.41, 1.0, 1.4, 0.6), (164.81, 1.6, 2.0, 0.07)))
    fundamental = note(40, 1.0, 1.4, stem="other")
    later = note(52, 1.6, 2.0, stem="other")

    filter_harmonics([fundamental, later], Settings(), audio=audio)

    assert accepted([fundamental, later]) == [fundamental, later]


def test_a_subharmonic_in_another_stem_is_not_a_reason_to_drop() -> None:
    """Cross-stem overlap is the resolver's business, not the harmonic filter's."""
    audio = audio_map(
        bass=stem_audio((82.41, 1.0, 1.6, 0.6)),
        other=stem_audio((164.81, 1.0, 1.6, 0.07)),
    )
    fundamental = note(40, 1.0, 1.5, stem="bass")
    upper = note(52, 1.0, 1.5, stem="other")

    filter_harmonics([fundamental, upper], Settings(), audio=audio)

    assert accepted([fundamental, upper]) == [fundamental, upper]


def test_harmonic_ratio_can_be_tuned_off_with_a_strict_margin() -> None:
    audio = audio_map(other=stem_audio((82.41, 1.0, 1.4, 0.6), (164.81, 1.0, 1.4, 0.07)))
    fundamental = note(40, 1.0, 1.4, stem="other")
    ghost = note(52, 1.0, 1.4, stem="other")

    filter_harmonics(
        [fundamental, ghost], Settings(), conflicts=ConflictSettings(harmonic_db_margin=40.0),
        audio=audio,
    )

    assert ghost.rejected is False


# --- confidence ---------------------------------------------------------------


def test_confidence_keeps_the_transcriber_value_without_evidence() -> None:
    plain = note(45, 1.0, 1.4, confidence=0.8)

    assign_confidence([plain], Settings())

    assert plain.confidence == pytest.approx(0.8)
    assert FLAG_LOW_CONFIDENCE not in plain.flags


def test_a_near_ghost_costs_confidence_and_gets_the_low_flag() -> None:
    doubtful = note(52, 1.0, 1.4, confidence=0.5)
    doubtful.harmonic_ratio = 0.5            # below the 0.6 rule, but close

    assign_confidence([doubtful], Settings())

    assert doubtful.confidence < 0.5
    assert doubtful.confidence < 0.30
    assert FLAG_LOW_CONFIDENCE in doubtful.flags
    assert doubtful.rejected is False


def test_a_wide_duplicate_win_is_rewarded_but_a_narrow_one_is_not() -> None:
    wide = note(45, 1.0, 1.4, confidence=0.6)
    wide.duplicate_margin_db = 8.0
    narrow = note(45, 2.0, 2.4, confidence=0.6)
    narrow.duplicate_margin_db = 3.5

    assign_confidence([wide, narrow], Settings())

    assert wide.confidence > narrow.confidence
    assert narrow.confidence < 0.6


def test_rejected_notes_get_zero_confidence() -> None:
    dropped = note(45, 1.0, 1.4, confidence=0.9)

    assign_confidence([dropped], Settings())

    assert dropped.confidence == pytest.approx(0.9)     # accepted: untouched
    dropped.rejected = True
    assign_confidence([dropped], Settings())
    assert dropped.confidence == 0.0


def test_confidence_is_not_multiplied_twice_by_a_second_pass() -> None:
    plain = note(45, 1.0, 1.4, confidence=0.5)
    plain.harmonic_ratio = 0.3

    assign_confidence([plain], Settings())
    first = plain.confidence
    assign_confidence([plain], Settings())

    assert plain.confidence == pytest.approx(first)


# --- whole stage --------------------------------------------------------------


def test_refine_notes_runs_the_five_steps_in_order() -> None:
    audio = audio_map(
        bass=stem_audio((110.0, 1.0, 1.6, 0.5)),
        other=stem_audio((110.0, 1.0, 1.6, 0.1), (164.81, 1.0, 1.6, 0.06),
                         (329.63, 1.0, 1.6, 0.008)),
    )
    bass = note(45, 1.0, 1.4, stem="bass", confidence=1.0)
    other_duplicate = note(45, 1.0, 1.4, stem="other", confidence=1.0)
    fundamental = note(52, 1.0, 1.4, stem="other", confidence=1.0)
    ghost = note(64, 1.0, 1.4, stem="other", confidence=1.0)

    notes = refine_notes([bass, other_duplicate, fundamental, ghost], Settings(), audio=audio)

    assert other_duplicate.rejected is True
    assert other_duplicate.reject_reason == f"{REASON_DUPLICATE}bass"
    assert ghost.rejected is True
    assert ghost.reject_reason == f"{REASON_HARMONIC}52"
    assert accepted(notes) == [bass, fundamental]
    assert 1 <= bass.velocity <= 127


def test_refine_stats_counts_reasons_per_stem() -> None:
    notes = [
        note(45, 1.0, 1.4, stem="bass"),
        note(45, 1.0, 1.4, stem="other", rejected=True, reason=f"{REASON_DUPLICATE}bass"),
        note(52, 2.0, 2.4, stem="other", rejected=True, reason=f"{REASON_HARMONIC}40"),
        note(53, 3.0, 3.4, stem="other", rejected=True, reason=REASON_WEAK_IN_STEM),
        note(54, 4.0, 4.4, stem="other", rejected=True, reason="short"),
    ]

    stats = refine_stats(notes)

    assert stats["total"] == {"total": 5, "accepted": 1, "weak_in_stem": 1, "duplicate": 1,
                              "harmonic": 1, "earlier_stages": 1, "ambiguous": 0,
                              "low_confidence": 0}
    assert stats["stems"]["other"]["notes"]["rejected_duplicate"] == 1
    assert stats["stems"]["other"]["notes"]["rejected_weak_in_stem"] == 1
    assert stats["stems"]["other"]["notes"]["rejected_earlier_stages"] == 1


def test_stem_paths_keeps_only_stems_with_a_file(tmp_path: Path) -> None:
    separation = SeparationResult(
        song=tmp_path / "song.mp3",
        stems=[Stem(name="bass", path=tmp_path / "bass.wav"), Stem(name="drums")],
    )

    assert stem_paths(separation) == {"bass": tmp_path / "bass.wav"}


# --- pipeline and CLI ---------------------------------------------------------


def _write_stems(tmp_path: Path) -> SeparationResult:
    """Two real wav files and a separation result pointing at them."""
    import soundfile

    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    bass_path = stems_dir / "bass.wav"
    drums_path = stems_dir / "drums.wav"
    soundfile.write(
        str(bass_path),
        stem_audio((110.0, 1.0, 1.6, 0.5), (110.0, 2.0, 2.4, 0.1)),
        SAMPLE_RATE,
    )
    soundfile.write(str(drums_path), stem_audio((60.0, 0.5, 0.6, 0.6)), SAMPLE_RATE)
    return SeparationResult(
        song=tmp_path / "song.mp3",
        stems=[Stem(name="drums", path=drums_path), Stem(name="bass", path=bass_path)],
        model="htdemucs",
        stems_dir=stems_dir,
    )


def _transcription() -> TranscriptionResult:
    """Notes as M3/M4 would hand them over: a drum hit and two bass notes."""
    return TranscriptionResult(
        song_stem_names=("drums", "bass"),
        notes=[
            NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100, confidence=0.9, stem="drums"),
            NoteEvent(pitch=45, start=1.0, end=1.4, velocity=90, confidence=1.0, stem="bass",
                      amplitude=0.5),
            NoteEvent(pitch=45, start=2.0, end=2.4, velocity=90, confidence=1.0, stem="bass",
                      amplitude=0.1),
        ],
        models={"drums": "onsets+spectral-classifier", "bass": "basic-pitch-onnx"},
    )


def test_refine_to_midi_writes_tracks_sidecars_and_the_count(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    separation = _write_stems(tmp_path)
    monkeypatch.setattr(pipeline_module, "separate_stems", lambda *a, **k: separation)
    monkeypatch.setattr(
        pipeline_module, "transcribe_stems", lambda *a, **k: _transcription()
    )
    settings = Settings(out_dir=tmp_path / "out")

    report = Pipeline(settings).refine_to_midi(song)

    assert report.accepted_before == 3
    assert report.accepted == 3
    assert set(report.midi_paths) == {"drums", "bass"}
    assert report.midi_paths["bass"].exists()
    assert report.midi_paths["drums"].read_bytes().startswith(b"MThd")
    for path in report.notes_json.values():
        assert path.exists()
    payload = json.loads(report.notes_json["bass"].read_text(encoding="utf-8"))
    assert payload["notes"][0]["energy_db"] is not None
    assert "confidence" in payload["notes"][0]
    assert report.stats_path is not None and report.stats_path.exists()
    stats = json.loads(report.stats_path.read_text(encoding="utf-8"))
    assert stats["notes_before"] == {"drums": 1, "bass": 2}
    assert stats["notes_after"] == 3


def test_refine_to_midi_reports_the_stems_it_could_not_transcribe(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    separation = _write_stems(tmp_path)
    transcription = _transcription()
    transcription.skipped["vocals"] = "вокал не транскрибируется: владелец поёт сам"
    monkeypatch.setattr(pipeline_module, "separate_stems", lambda *a, **k: separation)
    monkeypatch.setattr(pipeline_module, "transcribe_stems", lambda *a, **k: transcription)

    report = Pipeline(Settings(out_dir=tmp_path / "out")).refine_to_midi(song)

    assert "vocals" in report.skipped
    assert "vocals" not in report.notes


def test_cli_refine_prints_the_before_after_summary(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    midi_path = tmp_path / "bass.mid"
    midi_path.write_bytes(b"MThd")
    stats_path = tmp_path / "refine.json"
    stats_path.write_text("{}", encoding="utf-8")
    report = RefineRunReport(
        song=song,
        out_dir=tmp_path,
        notes={"bass": [note(45, 1.0, 1.4)]},
        before={"bass": 3},
        stats={
            "total": {"total": 3, "accepted": 1, "weak_in_stem": 0, "duplicate": 1, "harmonic": 1,
                      "earlier_stages": 0, "ambiguous": 0, "low_confidence": 1},
            "stems": {
                "bass": {
                    "notes": {"total": 3, "accepted": 1, "rejected_weak_in_stem": 0,
                              "rejected_duplicate": 1, "rejected_harmonic": 1,
                              "rejected_earlier_stages": 0},
                    "ambiguous": 0,
                    "low_confidence": 1,
                    "velocity": {"min": 60, "median": 60, "max": 60, "distinct": 1},
                    "energy_db": {"min": -20.0, "max": -20.0},
                }
            },
        },
        midi_paths={"bass": midi_path},
        stats_path=stats_path,
        timings={"refine": 1.5},
        elapsed_s=2.0,
    )
    monkeypatch.setattr(Pipeline, "refine_to_midi", lambda self, path: report)

    code = main(["refine", str(song), "--out", str(tmp_path / "out")])

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "3 нот до, 1 после" in out
    assert "отброшено: без энергии в стеме 0, дублей 1, гармонических призраков 1" in out
    assert "velocity 60–60" in out
    assert str(midi_path) in out


def test_refine_is_a_registered_command() -> None:
    from sunomidi_stemscribe.cli import build_parser

    parser = build_parser()
    actions = [action for action in parser._subparsers._group_actions]  # noqa: SLF001
    names = set(actions[0].choices)
    assert "refine" in names
