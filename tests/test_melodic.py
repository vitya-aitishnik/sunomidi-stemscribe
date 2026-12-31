"""Tests for the M4 melodic stage (``sunomidi_stemscribe.melodic``).

No real model runs here: basic-pitch is an injected fake that returns the same
``(start, end, pitch, amplitude)`` tuples the package returns, so every test
exercises our rules — short-note filter, register flags, monophony, fragment
merging, percentile velocity — in milliseconds.  The one test that touches the
package itself only imports it (``pytest.importorskip``) and checks that a
predictor callable can be built; it never runs inference.

The pipeline and CLI wiring is checked with monkeypatched stages, the same way
``tests/test_drums.py`` does it for M3.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sunomidi_stemscribe import melodic, pipeline as pipeline_module, transcription
from sunomidi_stemscribe.cli import EXIT_OK, main
from sunomidi_stemscribe.config import MelodicSettings, Settings, VelocitySettings
from sunomidi_stemscribe.errors import TranscriptionError
from sunomidi_stemscribe.melodic import (
    FLAG_ABOVE_REGISTER,
    FLAG_BELOW_REGISTER,
    REASON_CUT_SHORT,
    REASON_FRAGMENT,
    REASON_INSIDE,
    REASON_SAME_ONSET,
    REASON_SHORT,
    MelodicSummary,
    calibrate_velocities,
    drop_short_notes,
    enforce_monophony,
    flag_register,
    merge_fragments,
    pitch_name,
    predict_notes,
    summarize,
    transcribe_melodic_stem,
    write_melodic_midi,
)
from sunomidi_stemscribe.pipeline import MelodicRunReport, Pipeline
from sunomidi_stemscribe.separation import SeparationResult, Stem
from sunomidi_stemscribe.transcription import VOCALS_SKIPPED_REASON, NoteEvent
from sunomidi_stemscribe.velocity import velocity_from_percentiles


# --- helpers ------------------------------------------------------------------


def note(
    pitch: int,
    start: float,
    end: float,
    amplitude: float = 0.5,
    *,
    stem: str = "bass",
    rejected: bool = False,
    reason: str = "",
) -> NoteEvent:
    """A note event with the fields the M4 rules care about."""
    return NoteEvent(
        pitch=pitch,
        start=start,
        end=end,
        velocity=0,
        confidence=1.0,
        stem=stem,
        amplitude=amplitude,
        rejected=rejected,
        reject_reason=reason,
    )


def accepted(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Only the notes that survived, in the order given."""
    return [item for item in notes if not item.rejected]


def overlaps(notes: list[NoteEvent]) -> int:
    """How many pairs of accepted notes sound at the same time."""
    live = sorted(accepted(notes), key=lambda item: item.start)
    return sum(1 for earlier, later in zip(live, live[1:]) if later.start < earlier.end)


# --- settings -----------------------------------------------------------------


def test_melodic_settings_defaults_match_the_plan() -> None:
    settings = MelodicSettings()

    assert settings.min_note_s == 0.05
    assert settings.bass_low_pitch == 24          # C1 (drop-D бас играет D1)
    assert settings.bass_high_pitch == 60         # C4
    assert settings.onset_threshold == 0.5
    assert settings.frame_threshold == 0.3


def test_register_is_only_defined_for_bass() -> None:
    settings = MelodicSettings()

    assert settings.register_of("bass") == (24, 60)
    assert settings.register_of("other") is None
    assert settings.register_of("piano") is None


@pytest.mark.parametrize(
    "changes",
    [
        {"min_note_s": 0.0},
        {"same_onset_s": -0.01},
        {"same_onset_s": 0.05},
        {"onset_threshold": 1.5},
        {"frame_threshold": -0.1},
        {"bass_low_pitch": 61, "bass_high_pitch": 60},
        {"bass_high_pitch": 200},
    ],
)
def test_melodic_settings_reject_impossible_values(changes: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        MelodicSettings(**changes)


def test_poly_transcriber_is_basic_pitch_not_yourmt3() -> None:
    """YourMT3+ is GPL-3.0 on the code and cannot ship (docs/model-notes.md §4)."""
    assert Settings().models.poly_transcriber == "basic-pitch"


# --- velocity -----------------------------------------------------------------


def test_percentile_velocity_maps_p5_to_min_and_p95_to_max() -> None:
    energies = [0.01, 0.02, 0.03, 0.04, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    velocities = velocity_from_percentiles(energies, VelocitySettings())

    assert velocities[0] == 30
    assert velocities[-1] == 127
    assert velocities == sorted(velocities)
    assert len(set(velocities)) > 5


def test_percentile_velocity_clamps_outside_the_range() -> None:
    velocities = velocity_from_percentiles([0.1, 0.5, 0.9], VelocitySettings())

    assert velocities[0] == 30
    assert velocities[-1] == 127


def test_percentile_velocity_falls_back_when_there_is_no_spread() -> None:
    assert velocity_from_percentiles([0.4, 0.4, 0.4], VelocitySettings()) == [90, 90, 90]


def test_percentile_velocity_of_empty_input() -> None:
    assert velocity_from_percentiles([], VelocitySettings()) == []


def test_calibration_ignores_rejected_notes() -> None:
    """Debris must not set the p5 of the song."""
    notes = [
        note(40, 0.0, 0.2, 0.2),
        note(41, 0.2, 0.4, 0.9),
        note(60, 0.2, 0.4, 0.0001, rejected=True, reason=REASON_SHORT),
    ]

    calibrate_velocities(notes, VelocitySettings())

    assert notes[0].velocity == 30       # p5 of the accepted pair
    assert notes[1].velocity == 127      # p95 of the accepted pair
    assert notes[2].velocity == 0        # untouched: rejected


# --- short notes --------------------------------------------------------------


def test_notes_under_50_ms_are_dropped_as_debris() -> None:
    notes = [note(40, 1.0, 1.02), note(41, 2.0, 2.2)]

    result = drop_short_notes(notes, 0.05)

    assert notes[0].rejected is True
    assert notes[0].reject_reason == REASON_SHORT
    assert notes[1].rejected is False
    assert len(accepted(result)) == 1


def test_a_note_exactly_at_the_limit_survives() -> None:
    notes = [note(40, 1.0, 1.05)]

    drop_short_notes(notes, 0.05)

    assert notes[0].rejected is False


# --- register -----------------------------------------------------------------


def test_bass_note_above_c4_is_flagged_not_dropped() -> None:
    """PLAN.md: the track must have no note above C4 *without a flag*."""
    notes = [note(64, 1.0, 1.5, 0.8), note(40, 2.0, 2.5)]

    flag_register(notes, "bass", MelodicSettings())

    assert notes[0].flags == (FLAG_ABOVE_REGISTER,)
    assert notes[0].rejected is False
    assert notes[0].confidence == 0.5
    assert notes[1].flags == ()


def test_bass_note_below_e1_is_flagged() -> None:
    notes = [note(20, 1.0, 1.5)]

    flag_register(notes, "bass", MelodicSettings())

    assert notes[0].flags == (FLAG_BELOW_REGISTER,)


def test_register_edges_are_inside_the_range() -> None:
    notes = [note(28, 1.0, 1.5), note(60, 2.0, 2.5)]

    flag_register(notes, "bass", MelodicSettings())

    assert all(not item.flags for item in notes)


def test_polyphonic_stem_has_no_register_limit() -> None:
    notes = [note(88, 1.0, 1.5, stem="other")]

    flag_register(notes, "other", MelodicSettings())

    assert notes[0].flags == ()


def test_rejected_notes_are_not_flagged() -> None:
    notes = [note(70, 1.0, 1.02, rejected=True, reason=REASON_SHORT)]

    flag_register(notes, "bass", MelodicSettings())

    assert notes[0].flags == ()


# --- monophony ----------------------------------------------------------------


def test_same_onset_keeps_the_louder_note() -> None:
    notes = [note(40, 1.0, 1.5, 0.4), note(52, 1.01, 1.5, 0.9)]

    result = enforce_monophony(notes, MelodicSettings())

    assert [item.pitch for item in accepted(result)] == [52]
    assert notes[0].reject_reason == REASON_SAME_ONSET
    assert overlaps(result) == 0


def test_same_onset_tie_prefers_the_fundamental() -> None:
    """Equal amplitude: the lower pitch is the played note, the upper one is its harmonic."""
    notes = [note(52, 1.0, 1.5, 0.5), note(40, 1.01, 1.5, 0.5)]

    result = enforce_monophony(notes, MelodicSettings())

    assert [item.pitch for item in accepted(result)] == [40]


def test_fragment_inside_a_playing_note_is_dropped() -> None:
    notes = [note(40, 1.0, 2.0, 0.6), note(45, 1.2, 1.5, 0.3)]

    result = enforce_monophony(notes, MelodicSettings())

    assert [item.pitch for item in accepted(result)] == [40]
    assert notes[1].reject_reason == REASON_INSIDE


def test_new_attack_cuts_the_previous_note() -> None:
    notes = [note(40, 1.0, 2.0, 0.6), note(43, 1.4, 2.4, 0.6)]

    result = enforce_monophony(notes, MelodicSettings())

    live = accepted(result)
    assert [item.pitch for item in live] == [40, 43]
    assert live[0].end == pytest.approx(1.4)
    assert overlaps(result) == 0


def test_a_cut_shorter_than_50_ms_removes_the_weaker_note() -> None:
    # starts 40 ms apart: past the same-onset window, but the cut would leave
    # less than the 50 ms minimum, so the two notes fight for one slot.
    notes = [note(40, 1.0, 2.0, 0.4), note(43, 1.04, 2.4, 0.8)]

    result = enforce_monophony(notes, MelodicSettings())

    live = accepted(result)
    assert [item.pitch for item in live] == [43]
    assert notes[0].reject_reason == REASON_CUT_SHORT


def test_monophony_never_leaves_two_notes_at_once() -> None:
    messy = [
        note(28, 0.00, 0.30, 0.7), note(28, 0.10, 0.40, 0.2),
        note(31, 0.25, 0.60, 0.5), note(40, 0.55, 0.90, 0.9),
        note(41, 0.58, 0.62, 0.1), note(43, 0.80, 1.20, 0.4),
        note(43, 1.00, 1.40, 0.6), note(45, 1.30, 1.60, 0.3),
    ]

    result = enforce_monophony(messy, MelodicSettings())

    assert overlaps(result) == 0
    assert len(accepted(result)) >= 3


def test_sequential_notes_are_left_alone() -> None:
    notes = [note(40, 1.0, 1.5), note(43, 1.5, 2.0), note(45, 2.0, 2.5)]

    result = enforce_monophony(notes, MelodicSettings())

    assert len(accepted(result)) == 3


# --- fragments ----------------------------------------------------------------


def test_consecutive_same_pitch_fragments_are_joined() -> None:
    notes = [note(40, 1.0, 1.4), note(40, 1.41, 1.9)]

    result = merge_fragments(notes, MelodicSettings())

    live = accepted(result)
    assert len(live) == 1
    assert live[0].end == pytest.approx(1.9)
    assert notes[1].reject_reason == REASON_FRAGMENT


def test_different_pitches_are_never_joined() -> None:
    notes = [note(40, 1.0, 1.4), note(43, 1.4, 1.9)]

    result = merge_fragments(notes, MelodicSettings())

    assert len(accepted(result)) == 2


def test_a_repeated_note_with_a_gap_stays_two_notes() -> None:
    notes = [note(40, 1.0, 1.4), note(40, 1.6, 1.9)]

    result = merge_fragments(notes, MelodicSettings())

    assert len(accepted(result)) == 2


# --- predict / transcribe -----------------------------------------------------


def test_predict_notes_keeps_the_model_amplitude_and_sorts(tmp_path: Path) -> None:
    raw = [(2.0, 2.5, 43, 0.7), (1.0, 1.5, 40, 0.4)]

    notes = predict_notes(Path("bass.wav"), MelodicSettings(), stem="bass",
                          predictor=lambda path: raw)

    assert [item.pitch for item in notes] == [40, 43]
    assert notes[0].amplitude == pytest.approx(0.4)
    assert notes[0].stem == "bass"
    assert notes[0].velocity == 0


def test_predict_notes_wraps_a_model_failure(tmp_path: Path) -> None:
    def boom(path: object) -> list[tuple[float, float, int, float]]:
        raise RuntimeError("onnxruntime exploded")

    with pytest.raises(TranscriptionError, match="не смог прочитать"):
        predict_notes(Path("bass.wav"), MelodicSettings(), predictor=boom)


def test_transcribe_needs_a_stem_file() -> None:
    with pytest.raises(TranscriptionError, match="нет файла"):
        transcribe_melodic_stem(Stem(name="bass", path=None), Settings(), monophonic=True)


def test_transcribe_melodic_stem_applies_every_rule() -> None:
    raw = [
        (0.00, 0.50, 40, 0.20),    # real note
        (0.02, 0.06, 52, 0.90),    # 40 ms stub -> short
        (0.50, 1.00, 43, 0.90),    # real note
        (0.60, 1.05, 71, 0.50),    # above C4 -> flagged; cuts the 43 at 1.00
        (1.00, 1.40, 43, 0.85),    # next real note
        (1.41, 1.70, 43, 0.45),    # 10 ms later, same pitch -> fragment
    ]
    messages: list[str] = []

    notes = transcribe_melodic_stem(
        Stem(name="bass", path=Path("bass.wav")),
        Settings(),
        monophonic=True,
        progress=messages.append,
        predictor=lambda path: raw,
    )

    live = accepted(notes)
    assert [item.pitch for item in live] == [40, 43, 71, 43]
    assert overlaps(notes) == 0
    flagged = [item for item in live if item.flags == (FLAG_ABOVE_REGISTER,)]
    assert [item.pitch for item in flagged] == [71]
    reasons = {item.reject_reason for item in notes if item.rejected}
    assert REASON_SHORT in reasons
    assert REASON_FRAGMENT in reasons
    assert live[-1].end == pytest.approx(1.70)
    assert all(30 <= item.velocity <= 127 for item in live)
    assert any("basic-pitch" in message for message in messages)
    assert any("нот от модели" in message for message in messages)


def test_transcribe_melodic_stem_reports_an_empty_stem() -> None:
    messages: list[str] = []

    notes = transcribe_melodic_stem(
        Stem(name="bass", path=Path("bass.wav")),
        Settings(),
        monophonic=True,
        progress=messages.append,
        predictor=lambda path: [],
    )

    assert notes == []
    assert any("нот не найдено" in message for message in messages)


# --- summary ------------------------------------------------------------------


def test_summary_counts_every_reason() -> None:
    notes = [
        note(40, 0.0, 0.5, 0.2),
        note(41, 0.5, 1.0, 0.4),
        note(42, 1.0, 1.5, 0.6),
        note(43, 1.5, 2.0, 0.8),
        note(50, 2.0, 2.02, 0.1, rejected=True, reason=REASON_SHORT),
        note(51, 2.0, 2.5, 0.1, rejected=True, reason=REASON_SAME_ONSET),
        note(52, 2.6, 2.7, 0.1, rejected=True, reason=REASON_FRAGMENT),
    ]
    notes[2].flags = (FLAG_ABOVE_REGISTER,)
    calibrate_velocities(notes, VelocitySettings())

    summary = summarize(notes, "bass")

    assert summary.stem == "bass"
    assert summary.total == 7
    assert summary.accepted == 4
    assert summary.dropped_short == 1
    assert summary.dropped_overlap == 1
    assert summary.dropped_fragment == 1
    assert summary.flagged == 1
    assert (summary.pitch_min, summary.pitch_max) == (40, 43)
    assert summary.velocity_min == 30
    assert summary.velocity_max == 127


def test_summary_of_an_empty_stem_is_all_none() -> None:
    summary = summarize([], "bass")

    payload = summary.as_dict()

    assert payload["notes"]["accepted"] == 0
    assert payload["pitch"]["min"] is None
    assert payload["pitch"]["max"] is None
    assert payload["pitch"]["register"] is None
    assert payload["velocity"]["median"] is None


def test_pitch_names_use_scientific_notation() -> None:
    assert pitch_name(28) == "E1"
    assert pitch_name(60) == "C4"
    assert pitch_name(69) == "A4"
    assert pitch_name(None) == "—"


# --- MIDI ---------------------------------------------------------------------


def test_melodic_midi_is_written_with_the_gm_program(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")
    notes = [note(40, 0.0, 0.5, 0.5), note(71, 0.6, 1.0, 0.5)]
    calibrate_velocities(notes, VelocitySettings())

    path = write_melodic_midi(notes, tmp_path / "midi" / "bass.mid", bpm=88.24, name="bass")

    saved = pretty_midi.PrettyMIDI(str(path))
    instrument = saved.instruments[0]
    assert instrument.is_drum is False
    assert instrument.program == 33          # GM electric bass (finger)
    assert [item.pitch for item in instrument.notes] == [40, 71]
    times, tempi = saved.get_tempo_changes()
    assert tempi[0] == pytest.approx(88.24, rel=1e-3)


def test_melodic_midi_skips_rejected_but_keeps_flagged(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")
    notes = [note(40, 0.0, 0.5), note(71, 0.6, 1.0, rejected=True, reason=REASON_SHORT)]
    notes.append(note(45, 1.0, 1.5))
    notes[-1].flags = (FLAG_ABOVE_REGISTER,)

    path = write_melodic_midi(notes, tmp_path / "bass.mid", name="bass")

    saved = pretty_midi.PrettyMIDI(str(path))
    assert [item.pitch for item in saved.instruments[0].notes] == [40, 45]


def test_notes_sidecar_keeps_the_flags_and_reasons(tmp_path: Path) -> None:
    """The MIDI cannot carry flags; the sidecar must, or the flag is a rumour."""
    notes = [note(40, 0.0, 0.5, 0.5), note(71, 0.6, 1.0, 0.9)]
    flag_register(notes, "bass", MelodicSettings())
    calibrate_velocities(notes, VelocitySettings())
    notes.append(note(50, 2.0, 2.02, 0.1, rejected=True, reason=REASON_SHORT))
    summary = summarize(notes, "bass", register=(28, 60))

    path = melodic.write_melodic_notes_json(
        notes, tmp_path / "bass.notes.json", summary=summary, bpm=88.24,
        model="basic-pitch-onnx",
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model"] == "basic-pitch-onnx"
    assert payload["bpm"] == pytest.approx(88.24)
    assert payload["notes"][1]["flags"] == [FLAG_ABOVE_REGISTER]
    assert payload["notes"][1]["confidence"] == 0.5
    assert payload["notes"][2]["rejected"] is True
    assert payload["notes"][2]["reason"] == REASON_SHORT
    assert payload["summary"]["pitch"] == {
        "min": 40, "max": 71, "register": [28, 60], "in_register": 1,
    }


# --- real package, no inference ----------------------------------------------


def test_basic_pitch_imports_and_yields_a_predictor() -> None:
    """The ONNX path must be importable; the model itself is never run here."""
    pytest.importorskip("basic_pitch")
    import os

    from basic_pitch import ICASSP_2022_MODEL_PATH

    assert os.path.exists(str(ICASSP_2022_MODEL_PATH))
    assert str(ICASSP_2022_MODEL_PATH).endswith(".onnx")
    assert callable(melodic.build_predictor(MelodicSettings()))


# --- pipeline -----------------------------------------------------------------


def _song(tmp_path: Path) -> Path:
    path = tmp_path / "demo.mp3"
    path.write_bytes(b"ID3" + bytes(range(32)))
    return path


def test_melodic_to_midi_writes_one_file_per_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    song = _song(tmp_path)
    stems = [
        Stem(name="drums", path=tmp_path / "drums.wav"),
        Stem(name="bass", path=tmp_path / "bass.wav"),
        Stem(name="other", path=tmp_path / "other.wav"),
        Stem(name="vocals", path=tmp_path / "vocals.wav"),
    ]
    monkeypatch.setattr(
        pipeline_module,
        "separate_stems",
        lambda *a, **k: SeparationResult(song=song, stems=stems, model="htdemucs"),
    )

    def fake_transcribe(separation: SeparationResult, settings: Settings, **kwargs: object):
        result = transcription.TranscriptionResult(song_stem_names=tuple(separation.names()))
        result.skipped["vocals"] = VOCALS_SKIPPED_REASON
        result.models["bass"] = "basic-pitch-onnx"
        result.notes.append(NoteEvent(pitch=40, start=0.0, end=0.5, velocity=48, stem="bass"))
        result.notes.append(NoteEvent(pitch=43, start=0.5, end=1.0, velocity=96, stem="bass"))
        result.notes.append(NoteEvent(pitch=64, start=0.0, end=0.5, velocity=64, stem="other"))
        return result

    monkeypatch.setattr(pipeline_module, "transcribe_stems", fake_transcribe)

    report = Pipeline(Settings(out_dir=tmp_path / "out")).melodic_to_midi(song)

    assert set(report.midi_paths) == {"bass", "other"}
    assert all(path.exists() for path in report.midi_paths.values())
    assert set(report.notes_json) == {"bass", "other"}
    assert report.notes_json["bass"].name == "bass.notes.json"
    assert report.summaries["bass"].accepted == 2
    assert report.summaries["bass"].velocity_min == 48
    assert report.summaries["bass"].velocity_max == 96
    assert report.summaries["bass"].distinct_velocities == 2
    assert report.total_notes == 3
    assert report.skipped["vocals"] == VOCALS_SKIPPED_REASON
    assert "drums" in report.skipped
    assert report.bpm == 120.0
    assert report.timings["transcribe"] >= 0.0


def test_melodic_to_midi_uses_the_analysed_tempo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    song = _song(tmp_path)
    pipeline = Pipeline(Settings(out_dir=tmp_path / "out"))
    meta = pipeline.settings.meta_path(song)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"tempo": {"bpm": 88.24}}), encoding="utf-8")
    monkeypatch.setattr(
        pipeline_module,
        "separate_stems",
        lambda *a, **k: SeparationResult(song=song, stems=[Stem(name="bass")], model="htdemucs"),
    )
    monkeypatch.setattr(pipeline_module, "transcribe_stems", lambda *a, **k: (
        transcription.TranscriptionResult()
    ))

    report = pipeline.melodic_to_midi(song)

    assert report.bpm == pytest.approx(88.24)
    assert report.midi_paths == {}


# --- CLI ----------------------------------------------------------------------


def test_cli_melodic_prints_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    song = _song(tmp_path)
    midi_path = tmp_path / "bass.mid"
    midi_path.write_bytes(b"MThd")
    report = MelodicRunReport(
        song=song,
        out_dir=tmp_path,
        summaries={
            "bass": MelodicSummary(
                stem="bass", total=374, accepted=300, dropped_short=4,
                dropped_overlap=60, dropped_fragment=10, flagged=16,
                pitch_min=28, pitch_max=60, velocity_min=30, velocity_median=78,
                velocity_max=127, distinct_velocities=45,
            )
        },
        midi_paths={"bass": midi_path},
        skipped={"vocals": VOCALS_SKIPPED_REASON},
        bpm=88.24,
        timings={"transcribe": 12.5},
    )
    monkeypatch.setattr(Pipeline, "melodic_to_midi", lambda self, song: report)

    assert main(["melodic", str(song)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Мелодия: 300 нот" in out
    assert "E1–C4" in out
    assert "velocity 30–127" in out
    assert str(midi_path) in out
    assert "пропущен" in out
    assert "BPM в MIDI: 88.24" in out


def test_cli_melodic_reports_a_transcription_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    song = _song(tmp_path)

    def boom(self: Pipeline, song: Path) -> MelodicRunReport:
        raise TranscriptionError("basic-pitch не установлен", hint="pip install -e .[transcription]")

    monkeypatch.setattr(Pipeline, "melodic_to_midi", boom)

    assert main(["melodic", str(song)]) == 1
    err = capsys.readouterr().err
    assert "ошибка транскрипции" in err
    assert "transcription" in err
