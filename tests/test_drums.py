"""Tests for the M3 drum stage (``sunomidi_stemscribe.drums``).

Two kinds of test live here, and neither runs a real model:

* unit tests on handcrafted features, velocity calibration, bleeding and merging
  — pure arithmetic, no audio at all;
* integration tests on synthesised audio (a decaying 55 Hz tone for the kick, a
  band-limited noise burst for the hat), which exercise the real STFT and
  ``librosa.onset.onset_detect`` in about a second.

The pipeline and CLI wiring is checked with fakes: separation and transcription
are monkeypatched, so nothing loads demucs, beat_this or basic-pitch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sunomidi_stemscribe import drums, pipeline as pipeline_module, transcription
from sunomidi_stemscribe.cli import EXIT_OK, EXIT_RUNTIME, main
from sunomidi_stemscribe.config import DrumSettings, Settings, VelocitySettings
from sunomidi_stemscribe.drums import (
    DRUM_NOTES,
    HitFeatures,
    analyze_audio,
    calibrate_velocities,
    classify,
    drum_counts,
    features_at,
    to_note_event,
    transcribe_drums,
    write_drum_midi,
)
from sunomidi_stemscribe.errors import TranscriptionError
from sunomidi_stemscribe.pipeline import DrumRunReport, Pipeline
from sunomidi_stemscribe.separation import SeparationResult, Stem
from sunomidi_stemscribe.transcription import NoteEvent, transcribe_stems

SR = 44_100


# --- helpers ------------------------------------------------------------------


def features(**overrides: float) -> HitFeatures:
    """A neutral attack description with selected fields replaced."""
    base: dict[str, float] = {
        "start": 0.0,
        "kick_share": 0.25,
        "body_share": 0.5,
        "mid_share": 0.2,
        "high_share": 0.05,
        "centroid_hz": 1000.0,
        "flatness": 0.5,
        "peak": 0.5,
    }
    base.update(overrides)
    return HitFeatures(**base)  # type: ignore[arg-type]


def synth_session(hit: "object", times: tuple[float, ...], tail: float = 0.6) -> "object":
    """Place ``hit`` at ``times`` seconds into a silent buffer."""
    import numpy as np

    samples = np.zeros(int(SR * (max(times) + tail)))
    for start in times:
        index = int(start * SR)
        samples[index : index + len(hit)] += hit  # type: ignore[arg-type]
    return samples


def decay(n: int, rate: float) -> "object":
    """Exponential envelope over ``n`` samples."""
    import numpy as np

    return np.exp(-rate * np.arange(n) / SR)


def fade_in(signal: "object", ms: float = 2.0) -> "object":
    """Short fade-in, so the synthesis itself does not add a broadband click."""
    import numpy as np

    n = max(2, int(SR * ms / 1000))
    faded = np.array(signal, dtype=float)
    faded[:n] *= np.linspace(0.0, 1.0, n)
    return faded


def kick_hit() -> "object":
    """A decaying 55 Hz tone: the canonical kick."""
    import numpy as np

    n = int(0.35 * SR)
    return fade_in(0.9 * np.sin(2 * np.pi * 55 * np.arange(n) / SR) * decay(n, 14))


def hat_hit() -> "object":
    """Noise above 6 kHz with a fast decay: the canonical hi-hat."""
    import numpy as np

    rng = np.random.default_rng(3)
    n = int(0.20 * SR)
    spectrum = np.fft.rfft(rng.normal(0, 1.0, n))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spectrum[freqs < 6000] = 0.0
    bright = np.fft.irfft(spectrum, n=n)
    return fade_in(0.7 * bright * decay(n, 40))


# --- General MIDI map ---------------------------------------------------------


def test_gm_drum_notes_are_the_standard_ones() -> None:
    assert DRUM_NOTES["kick"] == 36
    assert DRUM_NOTES["snare"] == 38
    assert DRUM_NOTES["hihat"] == 42
    assert DRUM_NOTES["open_hihat"] == 46


# --- classification -----------------------------------------------------------


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        # measured on the test recording: a kick lives below 150 Hz with a low
        # centroid and almost no body-band energy
        (features(kick_share=0.81, body_share=0.04, mid_share=0.0, high_share=0.0,
                  centroid_hz=84.0, flatness=0.38), "kick"),
        # a snare: noisy body band around 1 kHz
        (features(kick_share=0.004, body_share=0.80, mid_share=0.18, high_share=0.006,
                  centroid_hz=1070.0, flatness=0.61), "snare"),
        # a hi-hat: everything in the middle and air bands, centroid above 3 kHz
        (features(kick_share=0.003, body_share=0.15, mid_share=0.79, high_share=0.042,
                  centroid_hz=3120.0, flatness=0.78), "hihat"),
    ],
)
def test_classify_typical_hits(sample: HitFeatures, expected: str) -> None:
    kind, confidence = classify(sample, DrumSettings())
    assert kind == expected
    assert 0.5 <= confidence <= 1.0


def test_classify_prefers_the_clear_winner() -> None:
    """A textbook kick must win by a wide margin, not by a coin flip."""
    _, confidence = classify(features(kick_share=0.9, body_share=0.02, mid_share=0.0,
                                      high_share=0.0, centroid_hz=60.0, flatness=0.3),
                             DrumSettings())
    assert confidence > 0.9


def test_classify_falls_back_when_nothing_scores() -> None:
    """No class fits: report the largest band share with an honest low confidence."""
    kind, confidence = classify(features(kick_share=0.0, body_share=0.2, mid_share=0.6,
                                         high_share=0.0, centroid_hz=2000.0, flatness=0.0),
                                DrumSettings())
    assert kind == "hihat"
    assert confidence == pytest.approx(0.2)


def test_open_hats_are_off_by_default() -> None:
    """The decay test is unreliable on a leaked stem, so it ships disabled."""
    assert DrumSettings().detect_open_hats is False


def test_open_hat_promotion_when_enabled() -> None:
    """With the decay test on, a long hat becomes GM 46 and a short one does not."""
    import dataclasses

    hat = features(centroid_hz=3120.0, flatness=0.78, mid_share=0.79, high_share=0.04,
                   body_share=0.15, kick_share=0.003)
    settings = DrumSettings(detect_open_hats=True, open_hat_min_decay_s=0.18)

    long_hat = dataclasses.replace(hat, decay_s=0.30)
    short_hat = dataclasses.replace(hat, decay_s=0.02)

    assert drums._hat_kind("hihat", long_hat, settings) == "open_hihat"
    assert drums._hat_kind("hihat", short_hat, settings) == "hihat"
    # the promotion never touches other pieces, and is no-op when disabled
    assert drums._hat_kind("snare", long_hat, settings) == "snare"
    assert drums._hat_kind("hihat", long_hat, DrumSettings()) == "hihat"


# --- velocity -----------------------------------------------------------------


def test_velocity_calibration_spans_the_configured_range() -> None:
    hits = [
        drums.DrumHit(kind="kick", start=index * 0.5, velocity=0, confidence=1.0,
                      features=features(start=index * 0.5, peak=peak))
        for index, peak in enumerate([0.05, 0.1, 0.2, 0.4, 0.8, 1.0])
    ]
    calibrate_velocities(hits, VelocitySettings(low_percentile=5, high_percentile=95))

    assert hits[0].velocity == VelocitySettings().min_velocity
    assert hits[-1].velocity == VelocitySettings().max_velocity
    velocities = [hit.velocity for hit in hits]
    assert velocities == sorted(velocities)
    assert len(set(velocities)) == len(velocities), "velocity must not collapse to one value"


def test_velocity_calibration_uses_fallback_for_flat_dynamics() -> None:
    hits = [
        drums.DrumHit(kind="snare", start=index * 0.5, velocity=0, confidence=1.0,
                      features=features(start=index * 0.5, peak=0.3))
        for index in range(4)
    ]
    calibrate_velocities(hits, VelocitySettings())
    assert {hit.velocity for hit in hits} == {VelocitySettings().fallback_velocity}


def test_velocity_calibration_ignores_an_empty_list() -> None:
    calibrate_velocities([], VelocitySettings())  # must not raise


# --- bleed gate and merging ---------------------------------------------------


def test_bleed_gate_drops_quiet_onsets() -> None:
    quiet = features(peak=0.0001)
    loud = [features(peak=0.5), features(peak=0.6), features(peak=0.55)]
    kept = drums._drop_bleed([quiet, *loud], DrumSettings(min_peak_ratio=0.01))
    assert kept == loud


def test_bleed_gate_keeps_everything_when_all_hits_are_similar() -> None:
    items = [features(peak=0.2), features(peak=0.21)]
    assert drums._drop_bleed(items, DrumSettings()) == items


def test_close_hits_are_merged_keeping_the_louder() -> None:
    loud = drums.DrumHit(kind="kick", start=1.0, velocity=90, confidence=1.0,
                         features=features(peak=0.8))
    quiet = drums.DrumHit(kind="kick", start=1.02, velocity=90, confidence=1.0,
                          features=features(peak=0.2))
    merged = drums._merge_close_hits([quiet, loud], min_gap_s=0.04)
    assert merged == [loud]


def test_distant_hits_are_both_kept() -> None:
    first = drums.DrumHit(kind="kick", start=1.0, velocity=90, confidence=1.0,
                          features=features(peak=0.8))
    second = drums.DrumHit(kind="snare", start=1.5, velocity=90, confidence=1.0,
                           features=features(peak=0.6))
    assert drums._merge_close_hits([first, second], min_gap_s=0.04) == [first, second]


# --- features and real onset detection ---------------------------------------


def test_features_at_reads_the_band_of_the_signal() -> None:
    """A spectrum that only lives in the kick band must report a kick's features."""
    import numpy as np

    settings = DrumSettings()
    freqs = np.linspace(0.0, SR / 2, settings.n_fft // 2 + 1)
    magnitude = np.zeros((len(freqs), 8))
    magnitude[(freqs >= 40) & (freqs <= 120), :] = 1.0

    measured = features_at(magnitude, freqs, 0, np.zeros(SR), SR, settings, fps=SR / settings.hop_length)

    assert measured.kick_share > 0.99
    assert classify(measured, settings)[0] == "kick"
    assert 40.0 <= measured.centroid_hz <= 120.0


def test_analyze_audio_finds_kicks() -> None:
    hits = analyze_audio(synth_session(kick_hit(), (0.5, 1.2, 1.9)), SR, DrumSettings())
    assert [hit.pitch for hit in hits] == [36, 36, 36]
    assert [round(hit.start, 1) for hit in hits] == [0.5, 1.2, 1.9]


def test_analyze_audio_finds_hihats() -> None:
    hits = analyze_audio(synth_session(hat_hit(), (0.5, 1.2, 1.9)), SR, DrumSettings())
    assert [hit.pitch for hit in hits] == [42, 42, 42]


def test_analyze_audio_returns_nothing_for_silence() -> None:
    import numpy as np

    assert analyze_audio(np.zeros(SR * 2), SR, DrumSettings()) == []
    assert analyze_audio(np.zeros(0), SR, DrumSettings()) == []


# --- notes, MIDI, counts ------------------------------------------------------


def test_to_note_event_carries_pitch_and_velocity() -> None:
    hit = drums.DrumHit(kind="snare", start=2.0, velocity=77, confidence=0.83,
                        features=features(peak=0.4))
    note = to_note_event(hit, stem="drums")
    assert (note.pitch, note.start, note.velocity) == (38, 2.0, 77)
    assert note.end > note.start
    assert note.confidence == pytest.approx(0.83)
    assert note.stem == "drums"
    assert not note.rejected


def test_write_drum_midi_puts_notes_on_the_percussion_channel(tmp_path: Path) -> None:
    import pretty_midi

    notes = [
        NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100),
        NoteEvent(pitch=38, start=1.0, end=1.1, velocity=80),
        NoteEvent(pitch=42, start=1.5, end=1.56, velocity=64),
        # rejected notes must not reach the file (M5 hands over its output)
        NoteEvent(pitch=38, start=2.0, end=2.1, velocity=90, rejected=True,
                  reject_reason="duplicate:other"),
    ]
    path = write_drum_midi(notes, tmp_path / "nested" / "drums.mid", bpm=88.24)

    assert path.exists()
    midi = pretty_midi.PrettyMIDI(str(path))
    assert len(midi.instruments) == 1
    instrument = midi.instruments[0]
    assert instrument.is_drum is True
    assert [note.pitch for note in instrument.notes] == [36, 38, 42]
    assert [note.velocity for note in instrument.notes] == [100, 80, 64]
    assert midi.get_tempo_changes()[1][0] == pytest.approx(88.24, rel=1e-3)


def test_write_drum_midi_falls_back_to_120_bpm(tmp_path: Path) -> None:
    import pretty_midi

    path = write_drum_midi([], tmp_path / "drums.mid", bpm=0.0)
    assert pretty_midi.PrettyMIDI(str(path)).get_tempo_changes()[1][0] == pytest.approx(120.0)


def test_drum_counts_groups_by_kind() -> None:
    notes = [
        NoteEvent(pitch=36, start=0.0, end=0.1),
        NoteEvent(pitch=38, start=0.5, end=0.6),
        NoteEvent(pitch=38, start=1.0, end=1.1),
        NoteEvent(pitch=42, start=1.5, end=1.6),
        NoteEvent(pitch=36, start=2.0, end=2.1, rejected=True),
    ]
    assert drum_counts(notes) == {"hihat": 1, "kick": 1, "snare": 2}


# --- reading a stem -----------------------------------------------------------


def test_transcribe_drums_needs_a_file() -> None:
    with pytest.raises(TranscriptionError, match="нет файла"):
        transcribe_drums(Stem(name="drums", path=None), Settings())


def test_transcribe_drums_reports_an_unreadable_file(tmp_path: Path) -> None:
    broken = tmp_path / "drums.wav"
    broken.write_bytes(b"not audio at all")
    with pytest.raises(TranscriptionError, match="не удалось прочитать"):
        transcribe_drums(Stem(name="drums", path=broken), Settings())


def test_transcribe_drums_returns_calibrated_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End of the stem path: audio -> hits -> calibrated notes."""
    import soundfile

    samples = synth_session(kick_hit(), (0.3, 0.9, 1.5))
    path = tmp_path / "drums.wav"
    soundfile.write(str(path), samples, SR)

    notes = transcribe_drums(Stem(name="drums", path=path), Settings())

    assert [note.pitch for note in notes] == [36, 36, 36]
    assert all(note.stem == "drums" for note in notes)
    velocity_settings = Settings().velocity
    assert all(
        velocity_settings.min_velocity <= note.velocity <= velocity_settings.max_velocity
        for note in notes
    )


# --- dispatch in the transcription stage -------------------------------------


def test_transcribe_stems_routes_melodic_stems_and_skips_vocals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4 routing: drums by M3, bass/other by basic-pitch, vocals not at all."""
    separation = SeparationResult(
        song=Path("song.mp3"),
        stems=[
            Stem(name="drums"),
            Stem(name="bass", path=Path("bass.wav")),
            Stem(name="other", path=Path("other.wav")),
            Stem(name="vocals", path=Path("vocals.wav")),
        ],
    )
    fake_notes = [NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100, stem="drums")]
    monkeypatch.setattr(drums, "transcribe_drums", lambda *a, **k: list(fake_notes))
    raw = [(0.0, 0.5, 40, 0.5), (0.5, 1.0, 43, 0.6)]

    result = transcribe_stems(separation, Settings(), predictor=lambda path: raw)

    assert [note.stem for note in result.notes] == ["drums", "bass", "bass", "other", "other"]
    assert result.models["drums"] == "onsets+spectral-classifier"
    assert result.models["bass"] == "basic-pitch-onnx"
    assert result.skipped == {"vocals": transcription.VOCALS_SKIPPED_REASON}
    assert result.pending == {}
    assert result.failed == {}
    assert result.counts() == {"drums": 1, "bass": 2, "other": 2}


def test_transcribe_stems_survives_a_broken_melodic_stem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stem without a file is reported, not fatal: the drum track still exists."""
    separation = SeparationResult(
        song=Path("song.mp3"), stems=[Stem(name="drums"), Stem(name="bass")]
    )
    monkeypatch.setattr(drums, "transcribe_drums", lambda *a, **k: [
        NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100, stem="drums")
    ])

    result = transcribe_stems(separation, Settings())

    assert result.counts() == {"drums": 1}
    assert "нет файла" in result.failed["bass"]
    assert "bass" not in result.skipped


def test_melodic_transcribers_differ_by_monophony() -> None:
    """Bass goes through the one-note rule; `other` keeps its chord."""
    raw = [(0.0, 0.4, 40, 0.5), (0.01, 0.4, 52, 0.9)]
    settings = Settings()

    mono = transcription.transcribe_monophonic(
        Stem(name="bass", path=Path("bass.wav")), settings, predictor=lambda path: raw
    )
    poly = transcription.transcribe_polyphonic(
        Stem(name="other", path=Path("other.wav")), settings, predictor=lambda path: raw
    )

    assert [note.pitch for note in mono if not note.rejected] == [52]
    assert [note.pitch for note in poly if not note.rejected] == [40, 52]


# --- pipeline ----------------------------------------------------------------


@pytest.fixture()
def song(tmp_path: Path) -> Path:
    """A stand-in mix file with a real audio extension."""
    path = tmp_path / "demo.mp3"
    path.write_bytes(b"ID3" + bytes(range(32)))
    return path


def _pipeline(tmp_path: Path) -> Pipeline:
    return Pipeline(Settings(out_dir=tmp_path / "out"))


def test_cached_bpm_reads_the_sidecar(tmp_path: Path, song: Path) -> None:
    pipeline = _pipeline(tmp_path)
    meta = pipeline.settings.meta_path(song)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"tempo": {"bpm": 88.24}}), encoding="utf-8")

    assert pipeline.cached_bpm(song) == pytest.approx(88.24)


def test_cached_bpm_defaults_to_120(tmp_path: Path, song: Path) -> None:
    assert _pipeline(tmp_path).cached_bpm(song) == 120.0


def test_cached_bpm_survives_a_broken_sidecar(tmp_path: Path, song: Path) -> None:
    pipeline = _pipeline(tmp_path)
    meta = pipeline.settings.meta_path(song)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text("{not json", encoding="utf-8")

    assert pipeline.cached_bpm(song) == 120.0


def test_drums_to_midi_runs_with_fakes(tmp_path: Path, song: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    stems = [Stem(name="drums", path=tmp_path / "drums.wav"), Stem(name="bass")]
    monkeypatch.setattr(
        pipeline_module,
        "separate_stems",
        lambda *a, **k: SeparationResult(song=song, stems=stems, model="htdemucs"),
    )
    monkeypatch.setattr(
        pipeline_module,
        "transcribe_drum_stem",
        lambda *a, **k: ([
            NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100, stem="drums"),
            NoteEvent(pitch=38, start=1.0, end=1.1, velocity=80, stem="drums"),
        ], "onsets+spectral-classifier"),
    )

    report = _pipeline(tmp_path).drums_to_midi(song)

    assert report.counts == {"kick": 1, "snare": 1}
    assert report.midi_path is not None and report.midi_path.exists()
    assert report.midi_path.name == "drums.mid"
    assert report.bpm == 120.0
    assert report.timings["transcribe"] >= 0.0


def test_drums_to_midi_uses_the_analysed_tempo(tmp_path: Path, song: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path)
    meta = pipeline.settings.meta_path(song)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"tempo": {"bpm": 88.24}}), encoding="utf-8")
    monkeypatch.setattr(
        pipeline_module,
        "separate_stems",
        lambda *a, **k: SeparationResult(song=song, stems=[Stem(name="drums")], model="htdemucs"),
    )
    monkeypatch.setattr(pipeline_module, "transcribe_drum_stem",
                        lambda *a, **k: ([], "onsets+spectral-classifier"))

    report = pipeline.drums_to_midi(song)

    assert report.bpm == pytest.approx(88.24)
    assert report.counts == {}


def test_run_exports_what_it_transcribed(tmp_path: Path, song: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A stem that failed must not cost the track that worked, nor the export."""
    from sunomidi_stemscribe.rhythm import AnalysisResult

    stems = [Stem(name="drums", path=tmp_path / "drums.wav"), Stem(name="bass")]
    monkeypatch.setattr(
        pipeline_module,
        "estimate_rhythm",
        lambda *a, **k: AnalysisResult(bpm=88.24, duration=2.0),
    )
    monkeypatch.setattr(
        pipeline_module,
        "separate_stems",
        lambda *a, **k: SeparationResult(song=song, stems=stems, model="htdemucs"),
    )
    monkeypatch.setattr(drums, "transcribe_drums", lambda *a, **k: [
        NoteEvent(pitch=36, start=0.5, end=0.6, velocity=100, stem="drums")
    ])

    report = _pipeline(tmp_path).run(song)

    assert report.transcription is not None
    assert report.notes[0].pitch == 36
    # Nothing is a placeholder any more; the bass stem had no file (M4 reported it).
    assert report.blocked == {}
    assert "bass" in report.transcription.failed
    assert report.exported is not None and report.exported.midi_path is not None
    assert report.exported.note_counts == {"drums": 1}
    assert report.exported.midi_path.is_file()


# --- CLI ----------------------------------------------------------------------


def test_cli_drums_prints_counts(tmp_path: Path, song: Path,
                                 monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    midi_path = tmp_path / "drums.mid"
    midi_path.write_bytes(b"MThd")
    report = DrumRunReport(
        song=song,
        out_dir=tmp_path,
        notes=[NoteEvent(pitch=36, start=0.5, end=0.6)],
        midi_path=midi_path,
        counts={"kick": 1, "snare": 2},
        bpm=88.24,
        timings={"transcribe": 1.5},
    )
    monkeypatch.setattr(Pipeline, "drums_to_midi", lambda self, song: report)

    assert main(["drums", str(song)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "бочка" in out and "1" in out
    assert "BPM в MIDI: 88.24" in out
    assert str(midi_path) in out


def test_cli_drums_reports_a_transcription_error(tmp_path: Path, song: Path,
                                                 monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    def boom(self: Pipeline, song: Path) -> DrumRunReport:
        raise TranscriptionError("нет стема", hint="запустите sunomidi_stemscribe stems")

    monkeypatch.setattr(Pipeline, "drums_to_midi", boom)

    assert main(["drums", str(song)]) == EXIT_RUNTIME
    err = capsys.readouterr().err
    assert "ошибка транскрипции" in err
    assert "sunomidi_stemscribe stems" in err
