"""Tests for M6 — one multitrack MIDI per song.

No model runs here.  Every test builds its notes by hand and reads the written
file back twice: with ``pretty_midi`` for the musical content (tracks, notes,
tempo, metre, velocity) and with ``mido`` for what pretty_midi does not expose
on read — the MIDI channel and the ``program_change`` of each track.  The
channel layout is a promise of M6 ("drums on 10, bass on 1 with program 33"), so
it is checked on the wire, not through a wrapper.

``meta.json`` is built by the same :func:`sunomidi_stemscribe.rhythm.analysis_payload` the
analysis stage uses, which is the point of the stage: M6 extends that payload
and never invents a second schema.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from sunomidi_stemscribe import pipeline as pipeline_module
from sunomidi_stemscribe.cli import EXIT_OK, EXIT_RUNTIME, main
from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.drums import write_drum_midi
from sunomidi_stemscribe.errors import ExportError
from sunomidi_stemscribe.export import (
    DRUM_CHANNEL,
    GM_PROGRAMS,
    base_stem,
    export,
    free_channels,
    measure_drift,
    ordered_stems,
    program_for,
    tempo_map,
)
from sunomidi_stemscribe.melodic import write_melodic_midi
from sunomidi_stemscribe.pipeline import Pipeline
from sunomidi_stemscribe.rhythm import AnalysisResult, RhythmResult, analysis_payload
from sunomidi_stemscribe.separation import SeparationResult, Stem
from sunomidi_stemscribe.transcription import NoteEvent, StemLevel, TranscriptionResult

BPM = 88.24
BEAT = 60.0 / BPM


def _mido():
    """Import mido on demand: the CLI test forbids heavy imports at module load."""
    import mido  # noqa: PLC0415

    return mido


def _pretty_midi():
    """Import pretty_midi on demand, for the same reason as :func:`_mido`."""
    import pretty_midi  # noqa: PLC0415

    return pretty_midi


# --- fixtures and helpers ------------------------------------------------------


def note(
    pitch: int,
    start: float,
    end: float,
    *,
    stem: str = "bass",
    velocity: int = 90,
    rejected: bool = False,
) -> NoteEvent:
    """One note event with the defaults every test starts from."""
    return NoteEvent(
        pitch=pitch,
        start=start,
        end=end,
        velocity=velocity,
        stem=stem,
        rejected=rejected,
        reject_reason="duplicate:bass" if rejected else "",
    )


def make_project(
    tmp_path: Path,
    *,
    bpm: float = BPM,
    bpm_mean: float | None = None,
    meter: int = 4,
    beats: int = 16,
    downbeats: int = 4,
    grid: Sequence[float] | None = None,
    downbeat_times: Sequence[float] | None = None,
) -> Path:
    """A song folder with the ``meta.json`` the analysis stage would have written."""
    project = tmp_path / "song"
    project.mkdir(parents=True, exist_ok=True)
    if grid is None:
        grid = [round(0.34 + index * BEAT, 6) for index in range(beats)]
    if downbeat_times is None:
        # One downbeat per bar: the metre decides how far apart they are.
        downbeat_times = grid[::meter][:downbeats] if downbeats else []
    result = RhythmResult(
        bpm=bpm,
        bpm_mean=bpm if bpm_mean is None else bpm_mean,
        meter=meter,
        beats=list(grid),
        downbeats=list(downbeat_times),
        key_root="C",
        key_mode="major",
        key_confidence=0.86,
        duration=163.2,
        meter_confidence=1.0,
    )
    payload = analysis_payload(
        result,
        song=Path("sample.mp3"),
        sha256="e4df64374bdd20aff31abcc9b38bc49a1c04d87462289c9321401631efc73851",
        size=3_473_283,
        device="cpu",
        elapsed_s=47.0,
    )
    (project / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return project


def read_tracks(path: Path) -> dict[str, tuple[int, int, bool, list[tuple[int, int]]]]:
    """Track name -> (channel, program, is_drum, [(pitch, velocity)]), from the file."""
    file = _mido().MidiFile(str(path))
    tracks: dict[str, tuple[int, int, bool, list[tuple[int, int]]]] = {}
    for track in file.tracks:
        names = [message.name for message in track if message.type == "track_name"]
        if not names:
            continue
        channel = next(
            (message.channel for message in track if message.type == "program_change"), None
        )
        program = next(
            (message.program for message in track if message.type == "program_change"), None
        )
        notes = [
            (message.note, message.velocity)
            for message in track
            if message.type == "note_on" and message.velocity > 0
        ]
        tracks[names[0]] = (
            int(channel) if channel is not None else -1,
            int(program) if program is not None else -1,
            channel == DRUM_CHANNEL,
            notes,
        )
    return tracks


def markers(path: Path) -> list[str]:
    """Marker texts of the conductor track, in file order."""
    file = _mido().MidiFile(str(path))
    return [
        message.text for message in file.tracks[0] if message.type == "marker"
    ]


# --- the multitrack file -------------------------------------------------------


def test_export_builds_one_track_per_stem(tmp_path: Path) -> None:
    """Drums on 10, bass on 1 with program 33, the rest on free channels."""
    project = make_project(tmp_path)
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=101),
        note(67, 0.5, 1.0, stem="other", velocity=88),
        note(72, 0.5, 1.0, stem="other", velocity=64),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]

    result = export(project, notes=notes)

    assert result.midi_path == project / "midi" / "sample.mid"
    assert result.midi_path.is_file() and result.size == result.midi_path.stat().st_size
    assert result.note_counts == {"bass": 1, "other": 2, "drums": 1}
    assert result.total_notes == 4

    tracks = read_tracks(result.midi_path)
    assert list(tracks) == ["bass", "other", "drums"]
    assert tracks["bass"][0] == 0 and tracks["bass"][1] == 33
    assert tracks["other"][0] == 1 and tracks["other"][1] == GM_PROGRAMS["other"]
    assert tracks["drums"][0] == DRUM_CHANNEL and tracks["drums"][2] is True
    # Velocity and pitch are copied, not recomputed.
    assert tracks["bass"][3] == [(40, 101)]
    assert tracks["other"][3] == [(67, 88), (72, 64)]
    assert tracks["drums"][3] == [(36, 118)]

    info = {track.name: track for track in result.tracks}
    assert (info["bass"].channel, info["bass"].program) == (1, 33)
    assert info["drums"].channel == 10
    assert info["other"].velocity_median == 88


def test_export_writes_tempo_and_time_signature(tmp_path: Path) -> None:
    """Tempo and metre come from the analysis, not from a 120 BPM default."""
    # Ten beats are three bars of three plus their last downbeat: no up-beat
    # tail, so a steady tempo really is one event.
    project = make_project(tmp_path, bpm=BPM, meter=3, beats=10)
    result = export(project, notes=[note(40, 0.2, 0.8)])

    midi = _pretty_midi().PrettyMIDI(str(result.midi_path))
    tempi = midi.get_tempo_changes()[1]
    # A grid that runs at one tempo is one event: repeated bars are merged.
    assert len(tempi) == 1 and tempi[0] == pytest.approx(BPM, abs=0.01)
    assert [(ts.numerator, ts.denominator) for ts in midi.time_signature_changes] == [(3, 4)]
    assert result.time_signature == (3, 4)
    assert result.tempo_events == 1
    assert midi.resolution == 480  # MIDI_TICKS_PER_BEAT, so bar markers land exactly


# --- the tempo map -------------------------------------------------------------


def test_tempo_map_puts_one_mark_on_every_bar() -> None:
    """A 2.8 s bar in 4/4 is 85.71 BPM, whatever the median of the song is."""
    downbeats = [0.5, 3.3, 6.0]
    beats = [0.5 + index * 0.7 for index in range(8)]

    marks = tempo_map(downbeats, beats=beats, meter=4)

    assert [round(mark.bpm, 2) for mark in marks] == [85.71, 88.89]
    assert [mark.bar for mark in marks] == [1, 2]
    # Bar two starts exactly four beats of ticks after bar one: that is what
    # keeps the bar lines of the DAW on the downbeats.
    assert marks[1].tick - marks[0].tick == 4 * 480
    assert marks[1].time - marks[0].time == pytest.approx(4 * 60.0 / marks[0].bpm)


def test_tempo_map_splits_a_bar_whose_beats_are_uneven() -> None:
    """A dropped beat inside a bar gets its own event, not a half-second error."""
    downbeats = [0.0, 3.32]
    beats = [0.0, 0.66, 1.38, 2.04, 3.32]  # the last interval is 1.28 s, the rest 0.7

    marks = tempo_map(downbeats, beats=beats, meter=4)

    assert [mark.tick for mark in marks] == [0, 480, 960, 1440]
    assert [round(mark.bpm, 1) for mark in marks] == [90.9, 83.3, 90.9, 46.9]


def test_tempo_map_needs_two_downbeats() -> None:
    """One downbeat is not a bar: the caller has to fall back to one tempo."""
    assert tempo_map([], beats=[0.0, 0.7], meter=4) == []
    assert tempo_map([1.0], beats=[1.0, 1.7], meter=4) == []


def test_export_without_downbeats_writes_one_tempo_from_the_mean(
    tmp_path: Path,
) -> None:
    """No downbeats: one set_tempo on the mean tempo, and the file says so."""
    project = make_project(tmp_path, bpm=BPM, bpm_mean=89.07, downbeats=0)

    result = export(project, notes=[note(40, 0.2, 0.8)])

    tempi = _pretty_midi().PrettyMIDI(str(result.midi_path)).get_tempo_changes()[1]
    assert len(tempi) == 1 and tempi[0] == pytest.approx(89.07, abs=0.01)
    assert result.tempo_events == 1
    assert result.warnings and "карта темпа" in result.warnings[0]
    payload = json.loads((project / "meta.json").read_text(encoding="utf-8"))
    assert payload["export"]["tempo_map"]["source"] == "mean"
    assert payload["export"]["warnings"] == result.warnings


def test_export_tempo_map_holds_the_grid_on_the_beats(tmp_path: Path) -> None:
    """A tempo change mid-song stays inside the tolerance instead of smearing."""
    beats: list[float] = []
    moment = 0.0
    for index in range(64):
        beats.append(round(moment, 6))
        moment += 60.0 / (BPM if index < 32 else 96.0)
    downbeats = beats[::4]
    project = make_project(tmp_path, grid=beats, downbeat_times=downbeats, bpm=BPM)

    result = export(project, notes=[note(40, 0.2, 0.8)])

    payload = json.loads((project / "meta.json").read_text(encoding="utf-8"))
    report = measure_drift(
        result.midi_path, payload["tempo"]["beats"], start=downbeats[0]
    )
    assert result.tempo_events >= 2  # both tempi made it into the file
    assert report.beats == len(beats)
    assert report.median_ms < 10.0 and report.max_ms < 50.0


def test_measure_drift_sees_one_tempo_running_late(tmp_path: Path) -> None:
    """The acceptance measure itself: a single slower tempo must show up."""
    path = tmp_path / "slow.mid"
    _pretty_midi().PrettyMIDI(resolution=480, initial_tempo=88.24).write(str(path))
    beats = [round(index * 0.6736, 6) for index in range(41)]  # 89.07 BPM

    report = measure_drift(path, beats)

    assert report.beats == 41
    assert report.median_ms > 100.0 and report.max_ms > 200.0


def test_meta_json_records_the_tempo_map(tmp_path: Path) -> None:
    """The sidecar keeps the map next to the tempo it was built from."""
    project = make_project(tmp_path)
    result = export(project, notes=[note(40, 0.2, 0.8)])

    block = json.loads((project / "meta.json").read_text(encoding="utf-8"))["export"][
        "tempo_map"
    ]
    assert block["source"] == "bars"
    assert block["events"] == result.tempo_events == len(block["marks"])
    assert block["start_time"] == pytest.approx(0.34)
    bars = [mark["bar"] for mark in block["marks"]]
    assert bars[0] == 1 and bars == sorted(bars)  # bar 1 first, never backwards


def test_export_keeps_note_durations(tmp_path: Path) -> None:
    """A note keeps the start and end the transcriber reported (seconds)."""
    project = make_project(tmp_path)
    export(project, notes=[note(52, 1.25, 2.75)])

    midi = _pretty_midi().PrettyMIDI(str(project / "midi" / "sample.mid"))
    written = midi.instruments[0].notes[0]
    assert written.start == pytest.approx(1.25, abs=1e-3)
    assert written.end == pytest.approx(2.75, abs=1e-3)


def test_export_gives_bass_the_first_channel(tmp_path: Path) -> None:
    """Track order follows the plan: bass first, others next, drums last."""
    project = make_project(tmp_path)
    notes = [
        note(60, 0.0, 0.2, stem="other"),
        note(60, 0.0, 0.2, stem="piano"),
        note(60, 0.0, 0.2, stem="lead"),
        note(40, 0.0, 0.2, stem="bass"),
        note(36, 0.0, 0.1, stem="drums"),
    ]

    result = export(project, notes=notes)

    channels = {track.name: track.channel for track in result.tracks}
    assert channels == {"bass": 1, "other": 2, "piano": 3, "lead": 4, "drums": 10}
    programs = {track.name: track.program for track in result.tracks}
    assert programs == {"bass": 33, "other": 25, "piano": 0, "lead": 81, "drums": 0}
    assert ordered_stems(["drums", "other", "bass"]) == ["bass", "other", "drums"]
    assert free_channels(2) == [0, 1] and DRUM_CHANNEL not in free_channels(20)


def test_export_skips_rejected_notes(tmp_path: Path) -> None:
    """M5 dropped notes stay out of the file; the reasons live in the sidecar."""
    project = make_project(tmp_path)
    notes = [
        note(40, 0.0, 0.5, velocity=100),
        note(40, 0.0, 0.5, stem="other", velocity=80, rejected=True),
    ]

    result = export(project, notes=notes)

    assert result.note_counts == {"bass": 1}
    assert read_tracks(result.midi_path)["bass"][3] == [(40, 100)]


# --- markers -------------------------------------------------------------------


def test_markers_are_off_by_default(tmp_path: Path) -> None:
    project = make_project(tmp_path)

    result = export(project, notes=[note(40, 0.0, 0.5)])

    assert result.markers == 0
    assert markers(result.midi_path) == []


def test_markers_write_one_per_bar_when_asked(tmp_path: Path) -> None:
    """One marker on the first beat of every bar, numbered from 1."""
    project = make_project(tmp_path, downbeats=4)

    result = export(project, notes=[note(40, 0.0, 0.5)], markers=True)

    assert result.markers == 4
    assert markers(result.midi_path) == ["1", "2", "3", "4"]
    # The music is untouched by the marker pass.
    assert read_tracks(result.midi_path)["bass"][3] == [(40, 90)]


# --- meta.json -----------------------------------------------------------------


def test_export_extends_meta_json_without_replacing_it(tmp_path: Path) -> None:
    """The analysis payload keeps its shape; only the ``export`` block is added."""
    project = make_project(tmp_path)
    before = json.loads((project / "meta.json").read_text(encoding="utf-8"))

    export(project, notes=[note(40, 0.0, 0.5), note(67, 0.0, 0.5, stem="other")])

    after = json.loads((project / "meta.json").read_text(encoding="utf-8"))
    for key in ("app", "source", "tempo", "key", "analysis"):
        assert after[key] == before[key], key
    assert after["export"]["midi"] == "midi/sample.mid"
    assert after["export"]["notes"] == {"total": 2, "by_stem": {"bass": 1, "other": 1}}
    assert [track["name"] for track in after["export"]["tracks"]] == ["bass", "other"]
    assert after["export"]["tracks"][0]["channel"] == 1
    assert after["export"]["bytes"] > 0


def test_export_without_meta_json_says_what_to_run(tmp_path: Path) -> None:
    project = tmp_path / "song"
    project.mkdir()

    with pytest.raises(ExportError) as info:
        export(project, notes=[note(40, 0.0, 0.5)])

    assert "meta.json" in str(info.value)
    assert "analyze" in info.value.hint


def test_meta_json_records_the_preset_of_the_run(tmp_path: Path) -> None:
    """``--preset`` lands in ``meta.json``: the folder says why it has four tracks."""
    project = make_project(tmp_path)
    notes = [note(40, 0.5, 1.2, stem="bass", velocity=104)]

    result = export(project, notes=notes, settings=Settings.from_cli(preset="simple"))

    payload = json.loads(result.meta_path.read_text(encoding="utf-8"))
    assert payload["preset"]["name"] == "simple"
    assert payload["preset"]["split_basis"] == "off"
    assert payload["preset"]["splits_stems"] is False
    # The analysis half is untouched, as before: the block is an addition.
    assert payload["tempo"]["bpm"] == pytest.approx(BPM, abs=0.001)


def test_meta_json_with_the_full_preset_pins_nothing(tmp_path: Path) -> None:
    project = make_project(tmp_path)

    result = export(
        project,
        notes=[note(40, 0.5, 1.2, stem="bass", velocity=104)],
        settings=Settings(),
    )

    payload = json.loads(result.meta_path.read_text(encoding="utf-8"))
    assert payload["preset"]["name"] == "full"
    assert payload["preset"]["split_basis"] is None


def test_a_standalone_export_without_settings_writes_no_preset_block(tmp_path: Path) -> None:
    """A library call has no run to describe: it adds no block it would have to invent."""
    project = make_project(tmp_path)

    result = export(project, notes=[note(40, 0.5, 1.2, stem="bass", velocity=104)])

    payload = json.loads(result.meta_path.read_text(encoding="utf-8"))
    assert "preset" not in payload


def test_export_builds_meta_from_analysis_when_sidecar_is_gone(tmp_path: Path) -> None:
    """A deleted sidecar is rebuilt through the analysis payload, not a new schema."""
    project = tmp_path / "song"
    project.mkdir()
    analysis = AnalysisResult(
        bpm=100.0,
        beats=(0.1, 0.7, 1.3, 1.9),
        downbeats=(0.1,),
        time_signature=(3, 4),
        duration=4.0,
    )

    result = export(project, notes=[note(40, 0.0, 0.5)], analysis=analysis)

    payload = json.loads((project / "meta.json").read_text(encoding="utf-8"))
    assert payload["tempo"]["bpm"] == 100.0
    assert payload["tempo"]["time_signature"] == [3, 4]
    assert payload["source"]["file"] == "song"
    assert payload["export"]["midi"] == "midi/song.mid"
    assert result.time_signature == (3, 4)


# --- per-stem files ------------------------------------------------------------


def test_export_keeps_a_midi_file_per_stem(tmp_path: Path) -> None:
    """The multitrack is added next to the per-stem files, which keep working."""
    project = make_project(tmp_path)

    result = export(
        project,
        notes=[
            note(40, 0.0, 0.5, velocity=100),
            note(67, 0.0, 0.5, stem="other", velocity=70),
            note(36, 0.0, 0.1, stem="drums", velocity=110),
        ],
    )

    written = {path.name for path in result.midi_files}
    assert written == {"bass.mid", "other.mid", "drums.mid", "sample.mid"}
    for name in ("bass.mid", "other.mid", "drums.mid"):
        assert (project / "midi" / name).is_file(), name
    drums = _pretty_midi().PrettyMIDI(str(project / "midi" / "drums.mid"))
    assert drums.instruments[0].is_drum is True
    bass = _pretty_midi().PrettyMIDI(str(project / "midi" / "bass.mid"))
    assert bass.instruments[0].program == 33


def test_export_reads_back_the_per_stem_files(tmp_path: Path) -> None:
    """Without notes in memory the export merges the files already on disk."""
    project = make_project(tmp_path)
    midi_dir = project / "midi"
    midi_dir.mkdir(parents=True)
    write_melodic_midi(
        [note(40, 0.0, 0.5, velocity=97), note(45, 0.6, 1.0, velocity=71)],
        midi_dir / "bass.mid",
        bpm=BPM,
        name="bass",
    )
    write_drum_midi(
        [note(38, 0.34, 0.44, stem="drums", velocity=120)],
        midi_dir / "drums.mid",
        bpm=BPM,
    )
    bass_before = (midi_dir / "bass.mid").read_bytes()

    result = export(project)

    assert result.note_counts == {"bass": 2, "drums": 1}
    assert (midi_dir / "bass.mid").read_bytes() == bass_before  # left untouched
    tracks = read_tracks(result.midi_path)
    assert tracks["bass"][3] == [(40, 97), (45, 71)]
    assert tracks["drums"][3] == [(38, 120)]
    assert tracks["drums"][2] is True


def test_second_export_does_not_fold_in_the_previous_multitrack(tmp_path: Path) -> None:
    """Re-exporting reads the per-stem files and never its own previous output."""
    project = make_project(tmp_path)
    notes = [note(40, 0.0, 0.5), note(67, 0.0, 0.5, stem="other")]
    first = export(project, notes=notes)

    second = export(project)  # reads the per-stem files, not the multitrack

    assert second.midi_path == first.midi_path
    assert second.note_counts == {"bass": 1, "other": 1}
    assert [track.name for track in second.tracks] == ["bass", "other"]
    assert len(list((project / "midi").glob("*.mid"))) == 3


def test_export_overwrites_on_repeat(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    export(project, notes=[note(40, 0.0, 0.5)])

    result = export(project, notes=[note(40, 0.0, 0.5), note(43, 0.6, 1.0), note(45, 1.1, 1.5)])

    assert result.note_counts == {"bass": 3}
    assert read_tracks(result.midi_path)["bass"][3] == [(40, 90), (43, 90), (45, 90)]
    assert [track.name for track in result.tracks] == ["bass"]


# --- errors --------------------------------------------------------------------


def test_empty_stem_set_is_a_clear_error(tmp_path: Path) -> None:
    project = make_project(tmp_path)

    with pytest.raises(ExportError) as info:
        export(project, notes=[])

    assert "нечего экспортировать" in str(info.value)
    assert "refine" in info.value.hint
    assert not (project / "midi" / "sample.mid").exists()


def test_missing_project_folder_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ExportError, match="каталог проекта не найден"):
        export(tmp_path / "nope", notes=[note(40, 0.0, 0.5)])


# --- pipeline and CLI ----------------------------------------------------------


def _fake_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Pipeline:
    """A pipeline whose heavy stages are replaced but whose export is real."""
    settings = Settings(out_dir=tmp_path / "out")
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=104),
        note(67, 0.5, 1.0, stem="other", velocity=72),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]
    stems = SeparationResult(
        song=tmp_path / "sample.mp3",
        stems=[Stem(name="bass", path=tmp_path / "bass.wav"),
               Stem(name="drums", path=tmp_path / "drums.wav")],
        model="htdemucs",
    )
    monkeypatch.setattr(pipeline_module, "estimate_rhythm", lambda *a, **k: AnalysisResult(
        bpm=BPM, beats=tuple(0.34 + index * BEAT for index in range(16)),
        downbeats=(0.34, 3.06), time_signature=(4, 4), duration=163.2,
    ))
    monkeypatch.setattr(pipeline_module, "separate_stems", lambda *a, **k: stems)
    monkeypatch.setattr(
        pipeline_module,
        "transcribe_stems",
        lambda *a, **k: TranscriptionResult(notes=notes, models={"bass": "basic-pitch"}),
    )
    monkeypatch.setattr(pipeline_module, "refine_notes", lambda notes, *a, **k: list(notes))
    return Pipeline(settings)


@pytest.fixture()
def song(tmp_path: Path) -> Path:
    """A file the pipeline accepts as input; nothing decodes it here."""
    path = tmp_path / "sample.mp3"
    path.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")
    return path


def test_pipeline_run_exports_the_multitrack(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _fake_pipeline(monkeypatch, tmp_path)

    report = pipeline.run(song)

    assert report.ready is True and report.blocked == {}
    assert report.exported is not None
    midi_path = report.exported.midi_path
    assert midi_path is not None and midi_path.is_file()
    assert midi_path.name == "sample.mid"
    assert read_tracks(midi_path)["drums"][0] == DRUM_CHANNEL
    payload = json.loads((tmp_path / "out" / "sample" / "meta.json").read_text(encoding="utf-8"))
    assert payload["export"]["notes"]["by_stem"] == {"bass": 1, "other": 1, "drums": 1}
    assert payload["tempo"]["bpm"] == pytest.approx(BPM, abs=0.001)


def test_cli_midi_prints_path_and_summary(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_pipeline(monkeypatch, tmp_path)

    code = main(["midi", str(song), "--out", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "MIDI multitrack:" in captured.out
    assert "sample.mid" in captured.out
    assert "канал 10" in captured.out
    assert "velocity 104/104/104" in captured.out
    assert "velocity 72/72/72" in captured.out
    assert "meta.json:" in captured.out


def test_cli_run_prints_the_same_summary(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_pipeline(monkeypatch, tmp_path)

    code = main(["run", str(song), "--out", str(tmp_path / "out"), "--markers"])

    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "MIDI multitrack:" in captured.out
    assert "маркеров по тактам: 2" in captured.out
    assert "Ещё не реализовано" not in captured.err


def test_cli_reports_an_empty_stem_set(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pipeline = _fake_pipeline(monkeypatch, tmp_path)
    monkeypatch.setattr(
        pipeline_module,
        "transcribe_stems",
        lambda *a, **k: TranscriptionResult(notes=[]),
    )

    code = main(["midi", str(song), "--out", str(tmp_path / "out")])

    err = capsys.readouterr().err
    assert code == EXIT_RUNTIME
    assert "ошибка экспорта" in err
    assert "Подсказка" in err


# --- a stem divided by --split-duration ----------------------------------------


def test_split_tracks_get_their_own_channels_and_programs(tmp_path: Path) -> None:
    """bass 1/33, then the two halves on the next free channels with 0 and 25."""
    project = make_project(tmp_path)
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=101),
        note(60, 0.5, 1.4, stem="other.acc", velocity=80),
        note(67, 0.5, 0.7, stem="other.lead", velocity=70),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]

    result = export(project, notes=notes)

    tracks = read_tracks(result.midi_path)
    assert list(tracks) == ["bass", "other.acc", "other.lead", "drums"]
    assert (tracks["other.acc"][0], tracks["other.acc"][1]) == (1, 0)   # grand piano
    assert (tracks["other.lead"][0], tracks["other.lead"][1]) == (2, 25)  # steel guitar
    assert tracks["drums"][0] == DRUM_CHANNEL and tracks["drums"][2] is True
    # The track name is the stem name, halves included: that is how the DAW shows it.
    info = {track.name: track for track in result.tracks}
    assert (info["other.acc"].channel, info["other.acc"].program) == (2, 0)
    assert (info["other.lead"].channel, info["other.lead"].program) == (3, 25)
    assert result.note_counts == {
        "bass": 1, "other.acc": 1, "other.lead": 1, "drums": 1,
    }


def test_programs_and_order_follow_the_split_suffix() -> None:
    """The suffix, not the stem name, decides the voice and the place of a track."""
    assert program_for("other.acc") == 0
    assert program_for("other.lead") == 25
    assert program_for("bass") == 33
    assert program_for("other") == 25
    assert program_for("mystery") == 0

    assert base_stem("other.acc") == "other"
    assert base_stem("piano.lead") == "piano"
    assert base_stem("other") == "other"

    assert ordered_stems(["drums", "other.lead", "bass", "other.acc"]) == [
        "bass", "other.acc", "other.lead", "drums",
    ]


def test_the_weighted_split_suffixes_get_programs_and_track_order() -> None:
    """``.pad`` is the warm pad (88), ``.chords`` the piano (0), ``.lead`` guitar (25)."""
    assert program_for("other.pad") == 88
    assert program_for("other.chords") == 0
    assert program_for("other.lead") == 25
    assert base_stem("other.pad") == "other"
    assert base_stem("other.chords") == "other"
    assert ordered_stems(["drums", "other.pad", "bass", "other.chords", "other.lead"]) == [
        "bass", "other.chords", "other.lead", "other.pad", "drums",
    ]


def test_the_median_split_suffixes_get_programs_and_track_order() -> None:
    """``other.long`` is the pad (88), ``other.short`` the comped figure (0), in order."""
    assert program_for("other.long") == 88
    assert program_for("other.short") == 0
    assert base_stem("other.long") == "other"
    assert base_stem("other.short") == "other"
    # The two halves of ``other`` sit right behind ``other``, before the guitar, and the
    # kit stays last on channel 10.
    assert ordered_stems(
        ["drums", "other.short", "bass", "guitar", "other.long"]
    ) == ["bass", "other.long", "other.short", "guitar", "drums"]


def test_the_five_tracks_of_the_two_preset_export_on_their_own_channels(
    tmp_path: Path,
) -> None:
    """bass 1/33, other.long 2/88, other.short 3/0, guitar 4/27, drums 10."""
    project = make_project(tmp_path)
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=101),
        note(60, 0.5, 1.4, stem="other.long", velocity=70),
        note(64, 0.6, 0.8, stem="other.short", velocity=90),
        note(67, 0.5, 0.9, stem="guitar", velocity=98),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]

    result = export(project, notes=notes)

    tracks = read_tracks(result.midi_path)
    assert list(tracks) == ["bass", "other.long", "other.short", "guitar", "drums"]
    # ``read_tracks`` reports the MIDI wire channel: bass 0, the halves 1 and 2.
    assert (tracks["other.long"][0], tracks["other.long"][1]) == (1, 88)   # pad
    assert (tracks["other.short"][0], tracks["other.short"][1]) == (2, 0)  # piano
    assert (tracks["guitar"][0], tracks["guitar"][1]) == (3, 27)           # clean guitar
    assert tracks["drums"][0] == DRUM_CHANNEL and tracks["drums"][2] is True
    # The DAW sees channels 1..4 for the melodic stems (wire 0..3), the kit on 10.
    info = {track.name: track for track in result.tracks}
    assert [info[name].channel for name in
            ("bass", "other.long", "other.short", "guitar", "drums")] == [1, 2, 3, 4, 10]
    # The stale whole-stem file of an earlier run is gone, the halves are not.
    assert not (project / "midi" / "other.mid").exists()


def test_the_vertical_split_suffixes_get_the_same_guitar_voice() -> None:
    """Both halves of a divided guitar are GM 27 — different roles, one instrument."""
    assert program_for("guitar.rhythm") == 27
    assert program_for("guitar.lead") == 27
    assert base_stem("guitar.rhythm") == "guitar"
    assert base_stem("guitar.lead") == "guitar"
    # The two halves sit right behind the guitar and in front of the kit, alphabetically
    # like every other pair of halves of the project (``other.chords``/``other.lead``).
    assert ordered_stems(
        ["drums", "guitar.rhythm", "bass", "guitar.lead"]
    ) == ["bass", "guitar.lead", "guitar.rhythm", "drums"]


def test_the_six_tracks_of_the_two_preset_export_on_their_own_channels(
    tmp_path: Path,
) -> None:
    """bass 1/33, other.long 2/88, other.short 3/0, guitar halves 4 and 5 on 27."""
    project = make_project(tmp_path)
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=101),
        note(60, 0.5, 1.4, stem="other.long", velocity=70),
        note(64, 0.6, 0.8, stem="other.short", velocity=90),
        note(55, 0.5, 0.8, stem="guitar.rhythm", velocity=98),
        note(72, 1.0, 1.5, stem="guitar.lead", velocity=112),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]

    result = export(project, notes=notes)

    tracks = read_tracks(result.midi_path)
    # Within one base stem the halves are alphabetical, as ``other.chords``/``.lead`` are.
    assert list(tracks) == [
        "bass", "other.long", "other.short", "guitar.lead", "guitar.rhythm", "drums",
    ]
    assert (tracks["guitar.lead"][0], tracks["guitar.lead"][1]) == (3, 27)
    assert (tracks["guitar.rhythm"][0], tracks["guitar.rhythm"][1]) == (4, 27)
    info = {track.name: track for track in result.tracks}
    assert [info[name].channel for name in
            ("bass", "other.long", "other.short",
             "guitar.lead", "guitar.rhythm", "drums")] == [1, 2, 3, 4, 5, 10]
    # The stale whole-stem file of the earlier ``guitar.mid`` run is gone.
    assert not (project / "midi" / "guitar.mid").exists()
    assert (project / "midi" / "guitar.rhythm.mid").exists()
    assert (project / "midi" / "guitar.lead.mid").exists()


def test_three_weighted_tracks_export_on_their_own_channels(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    notes = [
        note(40, 0.5, 1.2, stem="bass", velocity=101),
        note(60, 0.5, 0.7, stem="other.lead", velocity=80),
        note(64, 0.5, 0.9, stem="other.chords", velocity=75),
        note(67, 0.5, 1.4, stem="other.pad", velocity=70),
        note(36, 0.34, 0.44, stem="drums", velocity=118),
    ]

    result = export(project, notes=notes)

    tracks = read_tracks(result.midi_path)
    assert list(tracks) == ["bass", "other.chords", "other.lead", "other.pad", "drums"]
    assert tracks["other.lead"][1] == 25
    assert tracks["other.chords"][1] == 0
    assert tracks["other.pad"][1] == 88
    assert result.note_counts == {
        "bass": 1, "other.lead": 1, "other.chords": 1, "other.pad": 1, "drums": 1,
    }


def test_a_weighted_split_replaces_its_whole_stem_file(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    midi_dir = project / "midi"
    midi_dir.mkdir(parents=True)
    write_melodic_midi(
        [note(60, 0.0, 0.5, stem="other")], midi_dir / "other.mid", bpm=BPM, name="other"
    )

    result = export(
        project,
        notes=[
            note(60, 0.0, 0.3, stem="other.lead", velocity=80),
            note(64, 0.0, 1.0, stem="other.pad", velocity=70),
        ],
    )

    assert not (midi_dir / "other.mid").exists()
    assert (midi_dir / "other.lead.mid").is_file() and (midi_dir / "other.pad.mid").is_file()
    assert {path.name for path in result.midi_files} == {
        "other.lead.mid", "other.pad.mid", "sample.mid",
    }


def test_a_divided_stem_replaces_its_whole_stem_file(tmp_path: Path) -> None:
    """``other.mid`` must not stay next to its two halves, or a re-export doubles it."""
    project = make_project(tmp_path)
    midi_dir = project / "midi"
    midi_dir.mkdir(parents=True)
    write_melodic_midi(
        [note(60, 0.0, 0.5, stem="other")], midi_dir / "other.mid", bpm=BPM, name="other"
    )

    result = export(
        project,
        notes=[
            note(60, 0.0, 1.0, stem="other.acc", velocity=80),
            note(67, 0.0, 0.3, stem="other.lead", velocity=70),
        ],
    )

    assert not (midi_dir / "other.mid").exists()
    assert (midi_dir / "other.acc.mid").is_file() and (midi_dir / "other.lead.mid").is_file()
    assert {path.name for path in result.midi_files} == {
        "other.acc.mid", "other.lead.mid", "sample.mid",
    }
    acc = _pretty_midi().PrettyMIDI(str(midi_dir / "other.acc.mid"))
    lead = _pretty_midi().PrettyMIDI(str(midi_dir / "other.lead.mid"))
    assert acc.instruments[0].program == 0 and acc.instruments[0].name == "other.acc"
    assert lead.instruments[0].program == 25 and lead.instruments[0].name == "other.lead"


def test_pipeline_run_with_split_duration_exports_the_two_halves(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: a dense ``other`` comes out as ``.acc`` plus ``.lead``, and says so."""
    pipeline = _fake_pipeline(monkeypatch, tmp_path)
    dense = [
        note(
            60 + index,
            1.0 + index * 0.25,
            1.0 + index * 0.25 + (1.2 if index in (0, 4) else 0.08),
            stem="other",
            velocity=100,
        )
        for index in range(12)
    ]
    monkeypatch.setattr(
        pipeline_module,
        "transcribe_stems",
        lambda *a, **k: TranscriptionResult(notes=dense, models={"other": "basic-pitch"}),
    )
    pipeline.settings.humanize = replace(
        pipeline.settings.humanize, split_duration="auto"
    )

    report = pipeline.run(song)

    assert report.ready is True and report.exported is not None
    tracks = read_tracks(report.exported.midi_path)
    assert set(tracks) == {"other.acc", "other.lead"}
    assert tracks["other.acc"][1] == 0 and tracks["other.lead"][1] == 25

    payload = json.loads(
        (tmp_path / "out" / "sample" / "midi" / "humanize.json").read_text(encoding="utf-8")
    )
    assert payload["split"]["enabled"] is True and payload["split"]["applied"] is True
    assert payload["split"]["acc"] + payload["split"]["lead"] == 12
    assert payload["split"]["acc"] >= 1 and payload["split"]["lead"] >= 1


# --- the 6-source stem set and the empty stems --------------------------------


def test_the_guitar_stem_has_its_own_program() -> None:
    """``guitar`` is an instrument, not the fallback to the piano (program 0)."""
    assert program_for("guitar") == 27       # GM electric guitar (clean)
    assert program_for("piano") == 0         # acoustic grand
    # A divided guitar keeps a guitar voice; its long pad keeps the pad.
    assert program_for("guitar.lead") == 27
    assert program_for("guitar.acc") == 27
    assert program_for("guitar.pad") == 88


def test_a_6s_export_writes_guitar_and_piano_with_their_own_programs(
    tmp_path: Path,
) -> None:
    project = make_project(tmp_path)
    notes = [
        note(64, 0.5, 1.2, stem="guitar", velocity=98),
        note(48, 0.5, 0.9, stem="piano", velocity=70),
        note(60, 0.5, 1.0, stem="other", velocity=72),
    ]

    result = export(project, notes=notes)

    tracks = read_tracks(result.midi_path)
    assert tracks["guitar"][1] == 27 and tracks["piano"][1] == 0
    assert tracks["other"][1] == GM_PROGRAMS["other"]


def test_meta_explains_a_skipped_stem(tmp_path: Path) -> None:
    """A stem without a track must not vanish silently from the sidecar."""
    project = make_project(tmp_path)
    skipped = {
        "piano": {
            "reason": "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен",
            "rms_db": -56.12,
            "peak": 0.0654,
        }
    }

    result = export(project, notes=[note(64, 0.5, 1.2, stem="guitar")], skipped=skipped)

    payload = json.loads(result.meta_path.read_text(encoding="utf-8"))
    assert payload["skipped_stems"] == skipped
    assert "piano" not in result.note_counts
    assert not (project / "midi" / "piano.mid").exists()


def test_pipeline_writes_the_skipped_stems_to_both_sidecars(
    tmp_path: Path, song: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: no ``piano.mid``, and both sidecars say why."""
    pipeline = _fake_pipeline(monkeypatch, tmp_path)
    notes = [note(64, 0.5, 1.2, stem="guitar", velocity=98)]
    monkeypatch.setattr(
        pipeline_module,
        "transcribe_stems",
        lambda *a, **k: TranscriptionResult(
            notes=notes,
            models={"guitar": "basic-pitch-onnx"},
            skipped={"piano": "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен"},
            levels={"piano": StemLevel(rms_db=-56.123, peak=0.0654)},
        ),
    )

    report = pipeline.run(song)

    assert report.ready is True and report.exported is not None
    assert set(report.exported.note_counts) == {"guitar"}
    midi_dir = tmp_path / "out" / "sample" / "midi"
    assert not (midi_dir / "piano.mid").exists()
    humanize = json.loads((midi_dir / "humanize.json").read_text(encoding="utf-8"))
    meta = json.loads((midi_dir.parent / "meta.json").read_text(encoding="utf-8"))
    expected = {
        "reason": "стем пуст (RMS -56.1 дБ, peak 0.065), пропущен",
        "rms_db": -56.12,
        "peak": 0.0654,
    }
    assert humanize["skipped_stems"] == {"piano": expected}
    assert meta["skipped_stems"] == {"piano": expected}
    # The empty stem is a warning in the humanize sidecar, not a silent gap.
    assert any("piano" in item and "стем пуст" in item for item in humanize["warnings"])
