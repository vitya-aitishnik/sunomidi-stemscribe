"""Stage 6 — one multitrack ``.mid`` per song (M6).

Until now every stage wrote its own file: ``drums.mid``, ``bass.mid``,
``other.mid`` plus ``meta.json``.  This module collects them into the single
result the plan promises (PLAN.md §4, M6): one file that opens in Reaper,
Ableton or FL with one track per stem, GM programs on the right channels, the
tempo and the metre of the song baked in, and the note velocities exactly as M5
left them.

The tempo is written as a **map**, not as one number: every bar gets a
``set_tempo`` event at its downbeat, so the bar lines of the DAW stay on the
beats the analysis found (:func:`tempo_map` explains why a single tempo cannot
do that).  ``meta.json`` records the map next to the tempo it was built from.

Layout of the multitrack file:

* ``bass`` on channel 1 (wire channel 0) with program 33 — GM "Electric Bass
  (finger)"; the bass line is what a transcription is usually opened for, so it
  gets the first channel;
* the other melodic stems on the next free channels in a fixed order
  (:data:`STEM_ORDER`), each with its :data:`GM_PROGRAMS` program;
* percussion last, on channel 10 (wire channel 9) with the GM drum map M3
  already emits — ``pretty_midi`` puts every ``is_drum`` instrument there by
  itself.

Two inputs are possible, and both are supported on purpose:

* ``notes=`` — the in-memory result of the M5 stage.  This is what
  :meth:`sunomidi_stemscribe.pipeline.Pipeline.run` uses: no file is read back, so the
  file cannot disagree with the notes the report talks about.
* no ``notes`` — the per-stem ``.mid`` files already in ``<project>/midi/``.
  This is what ``sunomidi_stemscribe midi`` and the GUI need after a previous run, and
  it keeps the stage usable on its own.

``meta.json`` is **extended, not recreated**: the payload written by the
analysis stage (:func:`sunomidi_stemscribe.rhythm.analysis_payload`) is loaded, the
``export`` block is added, and the file is written back.  The tempo, metre,
beat grid and key keep their original shape, so nothing that reads
``meta.json`` has to learn a second schema.

Heavy imports (``pretty_midi``, ``mido``) stay inside the functions, so
``sunomidi_stemscribe --help`` and the tests that only build payloads stay light.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .config import APP_NAME, APP_VERSION, MIDI_TICKS_PER_BEAT, preset_block, slugify
from .errors import ExportError
from .rhythm import AnalysisResult, RhythmResult, analysis_payload
from .transcription import NoteEvent
from .velocity import PERCUSSION_STEMS

#: General MIDI program per stem, as the MIDI ``program_change`` value (0-based:
#: 33 is GM number 34, "Electric Bass (finger)").  Drum tracks ignore it.
GM_PROGRAMS: Final[dict[str, int]] = {
    "drums": 0,      # channel 10, program ignored
    "kick": 0,
    "snare": 0,
    "toms": 0,
    "hihat": 0,
    "cymbals": 0,
    "bass": 33,      # electric bass (finger)
    "other": 25,     # acoustic guitar (steel)
    "vocals": 54,    # synth voice
    "lead": 81,      # lead 1 (square)
    "piano": 0,      # acoustic grand
    # ``guitar`` is the 6-source model's own guitar stem.  It is a played line,
    # so it gets a guitar voice (GM 27, electric guitar clean), not the piano
    # program a missing key would give it: the owner's stem is a solo with a
    # long reverb tail, which a clean electric carries far better than a grand.
    "guitar": 27,    # electric guitar (clean)
}

#: Programs of the tracks of a divided stem, keyed by the suffix.  The legacy
#: halves are ``.acc`` (accompaniment, acoustic grand 0) and ``.lead`` (melody,
#: steel guitar 25).  The weighted base names its clusters from their centroids:
#: ``.pad`` is the long underlay (GM 89 "Pad 2 (warm)", 0-based 88), ``.chords`` the
#: comped chord figure (acoustic grand 0) and ``.lead`` the single-voice line (steel
#: guitar 25).  The median base (``--preset two``) has only a length to go by, so its
#: two halves get the voices of the roles they resemble: ``.long`` the pad, ``.short``
#: the comped figure.  A suffix rather than a stem name, so any dense stem
#: (``other``, ``piano``, ``guitar``) split the same way gets the same voices.
SPLIT_PROGRAMS: Final[dict[str, int]] = {
    ".acc": 0,
    ".lead": 25,
    ".pad": 88,
    ".chords": 0,
    ".long": 88,
    ".short": 0,
    # The vertical split of a guitar stem: both halves are the same instrument on the
    # same program (GM 27, electric guitar clean) and differ only in name and channel —
    # the rhythm is a comped guitar, the lead a solo guitar, not two different voices.
    ".rhythm": 27,
}


def program_for(name: str) -> int:
    """GM program of a track: the stem's own, or the one its split suffix names."""
    if name in GM_PROGRAMS:
        return GM_PROGRAMS[name]
    for suffix, program in SPLIT_PROGRAMS.items():
        if name.endswith(suffix):
            # A divided guitar keeps a guitar voice: the suffix names the *role*
            # (a line, an accompaniment), not a different instrument.
            if base_stem(name) == "guitar" and suffix != ".pad":
                return GM_PROGRAMS["guitar"]
            return program
    return 0


def base_stem(name: str) -> str:
    """``other.acc`` -> ``other``; a name without a split suffix is returned as is."""
    for suffix in SPLIT_PROGRAMS:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name

#: Wire channel of the GM percussion track (0-based; DAW channel 10).
DRUM_CHANNEL: Final[int] = 9

#: Track order of the multitrack file: the 4-stem model order (minus vocals,
#: which is never transcribed) with the 6-stem extras appended.  Percussion is
#: always placed last so that the melodic stems keep channels 1..n and the drum
#: track keeps 10.
STEM_ORDER: Final[tuple[str, ...]] = ("bass", "other", "piano", "guitar", "lead", "vocals")

#: Shortest note written, in seconds; a zero-length note is silently dropped by
#: most DAWs.
MIN_NOTE_S: Final[float] = 0.01

DEFAULT_BPM: Final[float] = 120.0
DEFAULT_TIME_SIGNATURE: Final[tuple[int, int]] = (4, 4)

#: A bar whose beat intervals differ by more than this factor is not evenly
#: played: one tempo for the whole bar would then put the inner beats far from
#: where they were played (a dropped beat, a fermata), so it gets one event per
#: beat instead.
EVEN_BAR_RATIO: Final[float] = 1.25

#: Shortest span that can carry a tempo event, in seconds; anything shorter is
#: a doubled beat and would produce a meaningless tempo.
MIN_TEMPO_SPAN_S: Final[float] = 0.05

#: Two tempi closer than this are the same tempo: no second event is written.
TEMPO_EPSILON_BPM: Final[float] = 1e-3

#: Tolerance for "this time is inside that bar", in seconds.
TIME_EPSILON_S: Final[float] = 1e-6

#: Name of the sidecar and of the folder holding the per-stem MIDI files.
META_NAME: Final[str] = "meta.json"
MIDI_DIR_NAME: Final[str] = "midi"


@dataclass(slots=True)
class TrackInfo:
    """One track of the multitrack file, as the CLI and ``meta.json`` show it."""

    name: str
    #: channel as a DAW shows it, 1..16 (the MIDI wire value is one less).
    channel: int
    #: MIDI ``program_change`` value; see :data:`GM_PROGRAMS`.
    program: int
    notes: int
    pitch_min: int
    pitch_max: int
    velocity_min: int
    velocity_median: int
    velocity_max: int
    is_drum: bool

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for ``meta.json``."""
        return {
            "name": self.name,
            "channel": self.channel,
            "program": self.program,
            "is_drum": self.is_drum,
            "notes": self.notes,
            "pitch": {"min": self.pitch_min, "max": self.pitch_max},
            "velocity": {
                "min": self.velocity_min,
                "median": self.velocity_median,
                "max": self.velocity_max,
            },
        }


@dataclass(slots=True)
class ExportResult:
    """Everything one export produced, for the CLI summary and the GUI."""

    #: the mix this project was made from (a name, the file need not exist).
    song: Path
    #: the multitrack file.
    midi_path: Path | None = None
    #: every MIDI file of the project, per-stem ones first, multitrack last.
    midi_files: list[Path] = field(default_factory=list)
    meta_path: Path | None = None
    #: track name -> written notes.
    note_counts: dict[str, int] = field(default_factory=dict)
    tracks: list[TrackInfo] = field(default_factory=list)
    #: how many bar markers were written (0 when not asked for).
    markers: int = 0
    bpm: float = DEFAULT_BPM
    time_signature: tuple[int, int] = DEFAULT_TIME_SIGNATURE
    #: bytes of the multitrack file.
    size: int = 0
    #: how many ``set_tempo`` events the map wrote (1 when it fell back).
    tempo_events: int = 0
    #: anything the export wants the user to know, e.g. a missing tempo map.
    warnings: list[str] = field(default_factory=list)

    @property
    def total_notes(self) -> int:
        """Notes over every track of the multitrack file."""
        return sum(self.note_counts.values())


@dataclass(slots=True, frozen=True)
class TempoMark:
    """One ``set_tempo`` event of the exported map."""

    #: absolute MIDI tick the tempo starts at.
    tick: int
    #: song time of that tick, in seconds.
    time: float
    #: tempo from this mark to the next one, BPM.
    bpm: float
    #: bar this mark starts; 1 is the first bar (the first downbeat).
    bar: int

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for ``meta.json``."""
        return {
            "bar": self.bar,
            "tick": self.tick,
            "time": round(self.time, 4),
            "bpm": round(self.bpm, 3),
        }


@dataclass(slots=True, frozen=True)
class DriftReport:
    """How far the exported tempo map drifts away from the analysed beats."""

    #: beats the map was measured against.
    beats: int = 0
    #: median absolute drift, milliseconds.
    median_ms: float = 0.0
    #: worst absolute drift, milliseconds.
    max_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary, for a report or ``meta.json``."""
        return {
            "beats": self.beats,
            "median_ms": round(self.median_ms, 2),
            "max_ms": round(self.max_ms, 2),
        }


# --- public API ---------------------------------------------------------------


def export(
    project_dir: Path | str,
    out_path: Path | str | None = None,
    *,
    notes: Sequence[NoteEvent] | None = None,
    analysis: AnalysisResult | None = None,
    markers: bool = False,
    per_stem: bool = True,
    skipped: Mapping[str, Any] | None = None,
    settings: Any = None,
) -> ExportResult:
    """Collect every available stem into one multitrack MIDI file.

    Parameters
    ----------
    project_dir:
        Song folder, e.g. ``out/sample``: the one holding ``meta.json`` and the
        ``midi/`` folder with the per-stem files.
    out_path:
        Target ``.mid``; defaults to ``<project>/midi/<song>.mid``.
    notes:
        Notes from the M5 stage.  When given they are the source of truth and
        the per-stem ``.mid`` files are rewritten from them (``per_stem``);
        when omitted the files already in ``<project>/midi/`` are read back.
    analysis:
        Only used when ``meta.json`` is missing: the payload is built from it
        through :func:`sunomidi_stemscribe.rhythm.analysis_payload` instead of inventing
        a second schema.
    markers:
        Write one MIDI marker on the first beat of every bar (M6: optional).
    per_stem:
        Rewrite ``<stem>.mid`` per stem while exporting from ``notes``.
    skipped:
        Stems that were deliberately not transcribed — vocals always, an empty
        stem when the gate caught it — as ``{stem: {reason, rms_db?, peak?}}``
        (:meth:`sunomidi_stemscribe.transcription.TranscriptionResult.skipped_payload`).
        Written into ``meta.json`` so a track missing from the file has its
        reason next to the tracks that are in it.
    settings:
        The :class:`~sunomidi_stemscribe.config.Settings` of the run.  Only the chosen
        ``--preset`` is written from it, into the ``preset`` block of ``meta.json``:
        the sidecar then answers "why four tracks here and seven there" without the
        command line.  ``None`` (a standalone export) adds no block.

    Returns
    -------
    ExportResult
        Multitrack path, per-track numbers, ``meta.json`` path and the tempo
        and metre that went into the file.

    Raises
    ------
    ExportError
        The project folder or ``meta.json`` is missing, or there is no stem
        with notes to write.
    """
    project = Path(project_dir).expanduser()
    if not project.is_dir():
        if analysis is None:
            raise ExportError(
                f"каталог проекта не найден: {project}",
                hint="укажите каталог песни, например out/<имя файла>",
            )
        # The caller handed the analysis over in memory: there is everything the
        # export needs, so the output folder is created instead of refused.
        project.mkdir(parents=True, exist_ok=True)

    payload = _load_meta(project, analysis)
    bpm = _payload_bpm(payload)
    bpm_mean = _payload_bpm_mean(payload)
    time_signature = _payload_time_signature(payload)
    downbeats = _payload_downbeats(payload)
    beats = _payload_beats(payload)

    target = (
        Path(out_path).expanduser()
        if out_path is not None
        else _default_midi_path(project, payload)
    )
    grouped = _collect_tracks(project, notes, target)
    if not grouped:
        raise ExportError(
            "нечего экспортировать: ни одного стема с нотами",
            hint=(
                "сначала транскрипция (sunomidi_stemscribe refine FILE) или проверьте "
                f"{project / MIDI_DIR_NAME}"
            ),
        )

    order = ordered_stems(grouped)
    if notes is not None and per_stem:
        _write_stem_files(project, grouped, bpm)

    midi, tracks, marker_ticks, marks, warnings = _build_midi(
        grouped,
        order,
        bpm,
        time_signature,
        downbeats,
        beats=beats,
        bpm_mean=bpm_mean,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(target))
    marker_count = _add_bar_markers(target, marker_ticks) if markers else 0

    # Every file the export leaves behind: the per-stem tracks first, the
    # multitrack last, whatever mix of "written now" and "already there" they are.
    midi_files = _stem_files(project, target)
    midi_files.append(target)

    payload = dict(payload)
    # The preset the run was made with: the answer to "why four tracks here and
    # seven there" stays in the folder after the command line is gone.
    if settings is not None:
        payload["preset"] = preset_block(
            getattr(settings, "preset", None) or "full"
        )
    # A stem with no track must not vanish without a trace: the sidecar says
    # which stems were left out and why (empty source, or vocals by design).
    if skipped:
        payload["skipped_stems"] = {
            stem: dict(entry) for stem, entry in skipped.items()
        }
    payload["export"] = {
        "milestone": "M6",
        "midi": _relative(target, project),
        "bytes": target.stat().st_size,
        "tracks": [track.as_dict() for track in tracks],
        "notes": {
            "total": sum(track.notes for track in tracks),
            "by_stem": {track.name: track.notes for track in tracks},
        },
        "per_stem": [_relative(path, project) for path in midi_files[:-1]],
        "markers": marker_count,
        "tempo_map": {
            "source": "bars" if marks else "mean",
            "events": len(marks),
            "start_tick": marks[0].tick if marks else 0,
            "start_time": round(marks[0].time, 4) if marks else 0.0,
            "marks": [mark.as_dict() for mark in marks],
        },
        "warnings": list(warnings),
    }
    meta_path = write_meta(project / META_NAME, payload)

    song = Path(payload.get("source", {}).get("file") or project.name)
    return ExportResult(
        song=song,
        midi_path=target,
        midi_files=midi_files,
        meta_path=meta_path,
        note_counts={track.name: track.notes for track in tracks},
        tracks=tracks,
        markers=marker_count,
        bpm=bpm,
        time_signature=time_signature,
        size=target.stat().st_size,
        tempo_events=len(marks) or 1,
        warnings=warnings,
    )


def tempo_map(
    downbeats: Sequence[float],
    *,
    beats: Sequence[float] = (),
    meter: int = DEFAULT_TIME_SIGNATURE[0],
    denominator: int = DEFAULT_TIME_SIGNATURE[1],
    resolution: int = MIDI_TICKS_PER_BEAT,
) -> list[TempoMark]:
    """One ``set_tempo`` per bar, measured on the downbeats (M6).

    A bar runs from one downbeat to the next, so its tempo is
    ``60 * meter / (next downbeat - this downbeat)``: a 2.68 s bar in 4/4 is
    89.55 BPM whatever the median of the whole song says.  Writing these events
    instead of one global tempo is what keeps the bar lines of the DAW on the
    beats the analysis found — a single tempo accumulates its error all the way
    to the end of the track (1.5 s over three minutes on the reference song),
    while every bar of this map re-anchors the grid on its own downbeat.

    Three cases the map has to survive:

    * **A bar with even beats** gets one event, ``60 * meter / span``.
    * **A bar with uneven beats** — a dropped beat, a fermata, the drummer's
      ritardando — gets one event per beat, its tempo taken from that single
      interval.  One tempo for the whole bar would put those beats up to half a
      second away from where they were played; per-beat events keep every beat
      one grid beat from its own position and still end on the next downbeat.
    * **The tail after the last downbeat** has no next downbeat to measure
      against, so it keeps the previous bar's tempo; if the tracker found beats
      in the tail, they are used one by one, which is strictly better than
      guessing.

    The tick of the first mark is the first downbeat, so bar lines fall on the
    downbeats by construction; an up-beat before it is a partial bar whose
    length is that tick.

    Parameters
    ----------
    downbeats:
        Downbeat times in seconds, ascending.
    beats:
        Beat times in seconds; only used to follow the beats inside a bar.
    meter:
        Beats per bar (the numerator of the time signature).
    denominator:
        Note value the beat is counted in (the denominator).  Ticks per beat
        and the tempo are both derived from it, so a 6/8 bar of 2.5 s is three
        quarter notes of 72 BPM and not six of 144.
    resolution:
        MIDI ticks per quarter note.

    Returns
    -------
    list[TempoMark]
        Ascending marks, or an empty list when fewer than two downbeats make a
        bar — the caller then falls back to a single tempo.
    """
    grid = _ascending_times(downbeats)
    beat_times = _ascending_times(beats)
    per_bar = max(1, int(meter))
    unit = 4.0 / max(1, int(denominator))
    # Quarters in a bar (3.0 for 6/8, 4.0 for 4/4) and ticks in one beat slot.
    quarters = per_bar * unit
    slot_ticks = max(1, int(round(resolution * unit)))
    bars = [
        (start, grid[index + 1])
        for index, start in enumerate(grid[:-1])
        if grid[index + 1] - start >= MIN_TEMPO_SPAN_S
    ]
    if not bars:
        return []

    first_bpm = 60.0 * quarters / (bars[0][1] - bars[0][0])
    tick = _time_to_tick(bars[0][0], first_bpm, resolution)
    cursor = bars[0][0]
    marks: list[TempoMark] = []
    for number, (start, end) in enumerate(bars, start=1):
        for bpm, slots in _bar_tempi(start, end, beat_times, per_bar, quarters):
            marks.append(TempoMark(tick=tick, time=cursor, bpm=bpm, bar=number))
            cursor += slots * 60.0 / bpm
            tick += slots * slot_ticks

    tail = [value for value in beat_times if value > cursor + TIME_EPSILON_S]
    if not tail:
        # The last bar keeps the previous tempo: there is nothing to measure it
        # against, and the notes end with the track anyway.
        marks.append(TempoMark(tick=tick, time=cursor, bpm=marks[-1].bpm, bar=len(bars) + 1))
        return _merge_same_tempo(marks)
    for value in tail:
        span = value - cursor
        if span < MIN_TEMPO_SPAN_S:
            continue
        bpm = 60.0 * unit / span
        marks.append(TempoMark(tick=tick, time=cursor, bpm=bpm, bar=len(bars) + 1))
        cursor = value
        tick += slot_ticks
    return _merge_same_tempo(marks)


def measure_drift(
    midi_path: Path | str,
    beats: Sequence[float],
    *,
    start: float | None = None,
) -> DriftReport:
    """Measure how far the grid of an exported file drifts from ``beats``.

    Reads the ``set_tempo`` events back out of the file, accumulates them into
    a time axis (exactly what a DAW plays with) and asks where each grid beat
    lands.  The k-th beat of the grid is ``k`` beats away from ``start``, so the
    comparison is a relative one: it measures drift, not the offset of the
    file's tick 0.

    Parameters
    ----------
    midi_path:
        The exported ``.mid``.
    beats:
        Beat times in seconds, e.g. ``meta.json`` -> ``tempo.beats``.
    start:
        Song time the grid starts on, normally the first downbeat.  Beats before
        it (an up-beat) are skipped, because the map does not describe them.
        Defaults to the first beat.

    Returns
    -------
    DriftReport
        Number of beats compared, median and worst absolute drift in ms.
    """
    import mido  # noqa: PLC0415 - heavy import, kept out of module scope

    midi = mido.MidiFile(str(midi_path))
    marks = _file_tempo_marks(midi)
    origin = float(start) if start is not None else float(beats[0])
    origin_tick = _tick_at(marks, midi.ticks_per_beat, origin)
    origin_time = _time_at(marks, midi.ticks_per_beat, origin_tick)
    grid = [float(value) for value in beats if float(value) >= origin - TIME_EPSILON_S]

    errors = [
        (_time_at(marks, midi.ticks_per_beat, origin_tick + index * midi.ticks_per_beat)
         - origin_time - (value - origin)) * 1000.0
        for index, value in enumerate(grid)
    ]
    if not errors:
        return DriftReport()
    magnitude = sorted(abs(error) for error in errors)
    middle = len(magnitude) // 2
    median = (
        magnitude[middle]
        if len(magnitude) % 2
        else 0.5 * (magnitude[middle - 1] + magnitude[middle])
    )
    return DriftReport(beats=len(errors), median_ms=median, max_ms=magnitude[-1])


def ordered_stems(names: Iterable[str]) -> list[str]:
    """Sort stem names into the track order of the multitrack file.

    Percussion goes last (channel 10 either way, but a stable order keeps the
    file comparable between runs), then :data:`STEM_ORDER`, then the rest
    alphabetically.  A split track is ordered by its **base** stem
    (``other.acc`` right behind ``other``), so dividing a stem keeps it in the
    place its instrument had in the file.
    """
    order = {name: index for index, name in enumerate(STEM_ORDER)}
    return sorted(
        names,
        key=lambda name: (
            name in PERCUSSION_STEMS,
            order.get(base_stem(name), len(STEM_ORDER)),
            name,
        ),
    )


def free_channels(count: int) -> list[int]:
    """``count`` MIDI channels (0-based) that skip the percussion channel."""
    pool = [channel for channel in range(16) if channel != DRUM_CHANNEL]
    return [pool[index % len(pool)] for index in range(count)]


def write_meta(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a ``meta.json`` payload and return the file path.

    The payload comes from the analysis stage and is only extended here, so the
    sidecar keeps one schema from M2 to M6.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps_meta(dict(payload)), encoding="utf-8")
    return target


def meta_payload(
    *,
    song: Path,
    analysis: AnalysisResult,
    notes: Sequence[NoteEvent],
    settings: Any = None,
) -> dict[str, Any]:
    """Build a ``meta.json`` dictionary without touching the disk.

    Pure and side-effect free, so the GUI can preview it and tests can compare
    it.  The analysis half is :func:`sunomidi_stemscribe.rhythm.analysis_payload`; this
    function only adds the note summary the export stage reports.
    """
    payload = _base_payload(analysis, song=Path(song))
    if settings is not None:
        payload["preset"] = preset_block(getattr(settings, "preset", None) or "full")
    accepted = [note for note in notes if not note.rejected]
    rejected = [note for note in notes if note.rejected]
    payload["notes"] = {
        "total": len(notes),
        "accepted": len(accepted),
        "by_stem": _count_by_stem(accepted),
        "rejected": [
            {"pitch": note.pitch, "start": round(note.start, 4),
             "stem": note.stem, "reason": note.reject_reason}
            for note in rejected
        ],
    }
    return payload


def dumps_meta(payload: dict[str, Any]) -> str:
    """Serialise a meta payload as UTF-8 JSON with stable formatting."""
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"


# --- tracks -------------------------------------------------------------------


def _collect_tracks(
    project: Path,
    notes: Sequence[NoteEvent] | None,
    target: Path,
) -> dict[str, list[NoteEvent]]:
    """Notes per stem: from memory when given, otherwise from the ``midi/`` files."""
    if notes is not None:
        grouped: dict[str, list[NoteEvent]] = {}
        for note in notes:
            if note.rejected:
                continue
            grouped.setdefault(note.stem or "track", []).append(note)
        return {name: group for name, group in grouped.items() if group}
    return _tracks_from_disk(project / MIDI_DIR_NAME, target)


def _tracks_from_disk(midi_dir: Path, target: Path) -> dict[str, list[NoteEvent]]:
    """Read the per-stem ``.mid`` files of ``midi_dir`` back into note events.

    A file with more than one instrument is a previous multitrack, and the
    target itself is always skipped, so a second export never folds its own
    output back in.  If two files claim the same stem the one with more notes
    wins, which keeps a stale leftover track from shrinking a good one.
    """
    if not midi_dir.is_dir():
        raise ExportError(
            f"нет каталога с MIDI стемов: {midi_dir}",
            hint=(
                "сначала транскрипция (sunomidi_stemscribe refine FILE) или запустите "
                "полный sunomidi_stemscribe run FILE"
            ),
        )
    pretty_midi = _pretty_midi()
    resolved = target.resolve()
    best: dict[str, list[NoteEvent]] = {}
    for path in sorted(midi_dir.glob("*.mid")):
        if path.resolve() == resolved:
            continue
        try:
            file = pretty_midi.PrettyMIDI(str(path))
        except Exception:  # noqa: BLE001 - a broken leftover must not stop the export
            continue
        if len(file.instruments) != 1:
            continue  # a multitrack, not a stem
        instrument = file.instruments[0]
        name = instrument.name or path.stem
        notes = [
            NoteEvent(
                pitch=int(note.pitch),
                start=float(note.start),
                end=float(note.end),
                velocity=int(note.velocity),
                stem=name,
            )
            for note in instrument.notes
        ]
        if not notes:
            continue
        if name not in best or len(notes) > len(best[name]):
            best[name] = notes
    return best


def _write_stem_files(
    project: Path, grouped: Mapping[str, list[NoteEvent]], bpm: float
) -> dict[str, Path]:
    """Rewrite ``<stem>.mid`` per stem from the final notes (M6 keeps them)."""
    from .drums import write_drum_midi  # noqa: PLC0415 - avoids a cycle via melodic
    from .melodic import write_melodic_midi  # noqa: PLC0415 - melodic imports program_for

    midi_dir = project / MIDI_DIR_NAME
    _drop_unsplit_stem_files(midi_dir, grouped)
    written: dict[str, Path] = {}
    for name, notes in grouped.items():
        target = midi_dir / f"{name}.mid"
        if name in PERCUSSION_STEMS:
            written[name] = write_drum_midi(notes, target, bpm=bpm)
        else:
            written[name] = write_melodic_midi(notes, target, bpm=bpm, name=name)
    return written


def _drop_unsplit_stem_files(
    midi_dir: Path, grouped: Mapping[str, list[NoteEvent]]
) -> list[str]:
    """Delete ``<stem>.mid`` of a stem this run divided into tracks.

    The previous stage wrote the whole instrument to ``<stem>.mid``.  If it stays
    next to the halves (``.acc``/``.lead`` or ``.pad``/``.chords``/``.lead``), a later
    ``sunomidi_stemscribe midi`` — which reads ``midi/*.mid`` back — would export the stem
    once more and the sidecar would list a track the file does not have.  Only a
    file of *this* project is touched, and only when at least one split track of the
    base is part of this export; an unrelated leftover is never removed.
    """
    removed: list[str] = []
    split_bases = {base_stem(name) for name in grouped if base_stem(name) != name}
    for base in sorted(split_bases):
        if base in grouped:
            continue  # the undivided stem is still part of this export
        stale = midi_dir / f"{base}.mid"
        if stale.is_file():
            stale.unlink()
            removed.append(stale.name)
    return removed


def _stem_files(project: Path, target: Path) -> list[Path]:
    """Per-stem files already on disk, for the CLI summary."""
    midi_dir = project / MIDI_DIR_NAME
    if not midi_dir.is_dir():
        return []
    resolved = target.resolve()
    return [path for path in sorted(midi_dir.glob("*.mid")) if path.resolve() != resolved]


# --- tempo map ----------------------------------------------------------------


def _ascending_times(values: Iterable[float] | Sequence[float]) -> list[float]:
    """Ascending, de-duplicated, non-negative times in seconds."""
    return sorted({round(float(value), 6) for value in values if float(value) >= 0.0})


def _time_to_tick(seconds: float, bpm: float, resolution: int) -> int:
    """Tick of ``seconds`` when the tempo is ``bpm`` from tick 0."""
    return int(round(seconds * bpm * resolution / 60.0))


def _bar_tempi(
    start: float, end: float, beats: Sequence[float], meter: int, quarters: float
) -> list[tuple[float, int]]:
    """Tempo segments of one bar as ``[(bpm, beats_in_segment), ...]``.

    The segments of a bar always add up to ``meter`` beats, so the next bar
    starts exactly ``meter`` beats later and its downbeat stays on the bar line.
    """
    inner = [value for value in beats if start + TIME_EPSILON_S < value < end - TIME_EPSILON_S]
    edges = [start, *inner, end]
    intervals = [
        later - earlier
        for earlier, later in zip(edges, edges[1:])
        if later - earlier >= MIN_TEMPO_SPAN_S
    ]
    bar_bpm = 60.0 * quarters / (end - start)
    if len(intervals) != meter:
        # The bar does not hold one beat per grid slot (a merged or an extra
        # beat): only the bar tempo keeps the bar lines together.
        return [(bar_bpm, meter)]
    if max(intervals) <= EVEN_BAR_RATIO * min(intervals):
        return [(bar_bpm, meter)]
    per_slot = quarters / meter
    return [(60.0 * per_slot / interval, 1) for interval in intervals]


def _merge_same_tempo(marks: list[TempoMark]) -> list[TempoMark]:
    """Drop marks that repeat the previous tempo or sit on the same tick."""
    merged: list[TempoMark] = []
    for mark in marks:
        if not merged:
            merged.append(mark)
            continue
        if mark.tick <= merged[-1].tick:
            continue
        if abs(mark.bpm - merged[-1].bpm) <= TEMPO_EPSILON_BPM:
            continue
        merged.append(mark)
    return merged


def _install_tempo_map(
    midi: Any,
    marks: Sequence[TempoMark],
    *,
    horizon_s: float,
    resolution: int = MIDI_TICKS_PER_BEAT,
) -> None:
    """Put ``marks`` into a fresh ``PrettyMIDI`` before it is written.

    ``pretty_midi`` has no public setter for a tempo map: it keeps the map as
    ``_tick_scales`` (``(tick, seconds per tick)``), writes one ``set_tempo`` per
    entry, and converts note seconds to ticks through the same list.  Both
    halves are what this stage needs, so the list is installed here and the
    tick-to-time table is rebuilt to cover ``horizon_s`` — without that second
    step the conversion would use the last segment for every note.
    """
    scales = [(0, 60.0 / (marks[0].bpm * resolution))]
    for mark in marks[1:]:
        if mark.tick <= scales[-1][0]:
            continue
        scale = 60.0 / (mark.bpm * resolution)
        if scale == scales[-1][1]:
            continue
        scales.append((int(mark.tick), scale))
    midi._tick_scales = scales  # noqa: SLF001 - the only way pretty_midi exposes it
    fastest = min(scale for _, scale in scales)
    midi._update_tick_to_time(int(horizon_s / fastest) + resolution)  # noqa: SLF001


def _file_tempo_marks(midi: Any) -> list[tuple[int, int]]:
    """``(tick, microseconds per quarter)`` read back out of a MIDI file."""
    marks: list[tuple[int, int]] = []
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                marks.append((int(tick), int(message.tempo)))
    marks.sort()
    if not marks or marks[0][0] != 0:
        marks.insert(0, (0, 500_000))  # MIDI default, 120 BPM
    return marks


def _time_at(marks: Sequence[tuple[int, int]], resolution: int, tick: int) -> float:
    """Seconds at ``tick``, accumulated segment by segment from the map."""
    seconds = 0.0
    for index, (start, tempo) in enumerate(marks):
        if index + 1 == len(marks) or tick <= marks[index + 1][0]:
            return seconds + (tick - start) * tempo / (1e6 * resolution)
        end = marks[index + 1][0]
        seconds += (end - start) * tempo / (1e6 * resolution)
    return seconds


def _tick_at(marks: Sequence[tuple[int, int]], resolution: int, seconds: float) -> int:
    """Inverse of :func:`_time_at`: the tick at ``seconds``."""
    elapsed = 0.0
    for index, (start, tempo) in enumerate(marks):
        if index + 1 == len(marks):
            return int(round(start + (seconds - elapsed) * 1e6 * resolution / tempo))
        end = marks[index + 1][0]
        span = (end - start) * tempo / (1e6 * resolution)
        if seconds <= elapsed + span:
            return int(round(start + (seconds - elapsed) * 1e6 * resolution / tempo))
        elapsed += span
    return marks[-1][0]


# --- MIDI ---------------------------------------------------------------------


def _build_midi(
    grouped: Mapping[str, list[NoteEvent]],
    order: Sequence[str],
    bpm: float,
    time_signature: tuple[int, int],
    downbeats: Sequence[float],
    *,
    beats: Sequence[float] = (),
    bpm_mean: float | None = None,
) -> tuple[Any, list[TrackInfo], list[tuple[int, str]], list[TempoMark], list[str]]:
    """Build the multitrack file: tempo map, metre, one named track per stem.

    Returns the ``pretty_midi.PrettyMIDI`` object, the per-track numbers, the
    bar marker ticks (empty when the song has no downbeats), the tempo marks
    that went in and any warning the export wants to report.
    """
    pretty_midi = _pretty_midi()
    melodic = [name for name in order if name not in PERCUSSION_STEMS]
    channels = free_channels(len(melodic))
    numerator, denominator = time_signature

    marks = tempo_map(
        downbeats, beats=beats, meter=int(numerator), denominator=int(denominator)
    )
    warnings: list[str] = []
    fallback = bpm_mean if bpm_mean is not None and bpm_mean > 0 else bpm
    if marks:
        initial_tempo = marks[0].bpm
    else:
        initial_tempo = fallback if fallback > 0 else DEFAULT_BPM
        warnings.append(
            "карта темпа не построена (нет downbeats): записан один темп "
            f"{initial_tempo:.3f} BPM — к концу трека сетка уйдёт от долей"
        )

    midi = pretty_midi.PrettyMIDI(
        resolution=MIDI_TICKS_PER_BEAT,
        initial_tempo=initial_tempo,
    )
    midi.time_signature_changes.append(
        pretty_midi.TimeSignature(int(numerator), int(denominator), 0.0)
    )

    tracks: list[TrackInfo] = []
    channel_of: dict[str, int] = {}
    for index, name in enumerate(melodic):
        channel_of[name] = channels[index]

    for name in order:
        group = grouped[name]
        is_drum = name in PERCUSSION_STEMS
        program = program_for(name)
        instrument = pretty_midi.Instrument(program=program, is_drum=is_drum, name=name)
        for note in group:
            start = max(0.0, float(note.start))
            end = max(float(note.end), start + MIN_NOTE_S)
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=_clamp_velocity(note.velocity),
                    pitch=int(min(127, max(0, note.pitch))),
                    start=start,
                    end=end,
                )
            )
        midi.instruments.append(instrument)
        wire = DRUM_CHANNEL if is_drum else channel_of[name]
        tracks.append(_track_info(name, wire, program, is_drum, group))

    if marks:
        ends = [float(note.end) for group in grouped.values() for note in group]
        horizon = max([*ends, marks[-1].time, float(downbeats[-1])])
        _install_tempo_map(midi, marks, horizon_s=horizon)

    marker_ticks = [
        (int(midi.time_to_tick(float(time_s))), str(bar))
        for bar, time_s in enumerate(downbeats, start=1)
    ]
    return midi, tracks, marker_ticks, marks, warnings


def _track_info(
    name: str,
    wire_channel: int,
    program: int,
    is_drum: bool,
    notes: Sequence[NoteEvent],
) -> TrackInfo:
    """Per-track numbers for the CLI summary and ``meta.json``."""
    pitches = sorted(int(note.pitch) for note in notes)
    velocities = sorted(_clamp_velocity(note.velocity) for note in notes)
    return TrackInfo(
        name=name,
        channel=wire_channel + 1,
        program=program,
        notes=len(notes),
        pitch_min=pitches[0],
        pitch_max=pitches[-1],
        velocity_min=velocities[0],
        velocity_median=velocities[len(velocities) // 2],
        velocity_max=velocities[-1],
        is_drum=is_drum,
    )


def _add_bar_markers(path: Path, markers: Sequence[tuple[int, str]]) -> int:
    """Write one ``marker`` meta event per bar into the conductor track.

    ``pretty_midi`` has no marker support (it writes ``text`` events, which
    Reaper shows as track notes, not as markers), so the file is opened with
    ``mido`` afterwards and the markers are merged into track 0 by absolute
    tick.  Returns how many markers went in.
    """
    if not markers:
        return 0
    import mido  # noqa: PLC0415 - heavy import, kept out of module scope

    mid = mido.MidiFile(str(path))
    if not mid.tracks:
        return 0
    events: list[tuple[int, Any]] = []
    tick = 0
    for message in mid.tracks[0]:
        tick += message.time
        events.append((tick, message))
    tail = [message for at, message in events if message.type == "end_of_track"]
    body = [(at, message) for at, message in events if message.type != "end_of_track"]
    for at, text in markers:
        body.append((int(at), mido.MetaMessage("marker", text=text, time=0)))
    body.sort(key=lambda pair: pair[0])  # stable: original events keep their order

    previous = 0
    for at, message in body:
        message.time = at - previous
        previous = at
    for message in tail:
        message.time = 1
    mid.tracks[0] = mido.MidiTrack([message for _, message in body] + tail)
    mid.save(str(path))
    return len(markers)


def _clamp_velocity(velocity: int) -> int:
    """MIDI velocity, clamped to ``1..127`` (0 would be a note-off)."""
    return int(min(127, max(1, velocity)))


def _pretty_midi() -> Any:
    """Import pretty_midi or explain how to install it."""
    try:
        import pretty_midi  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - part of the export extra
        raise ExportError(
            "pretty_midi не установлен: экспорт MIDI невозможен",
            hint="установите зависимости: pip install -e .[transcription]",
        ) from exc
    return pretty_midi


# --- meta.json ----------------------------------------------------------------


def _load_meta(project: Path, analysis: AnalysisResult | None) -> dict[str, Any]:
    """Load the analysis payload, which this stage extends rather than rewrites."""
    for candidate in _meta_candidates(project, analysis):
        if candidate.is_file():
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ExportError(
                    f"не удалось прочитать {candidate}: {exc}",
                    hint="перезапустите анализ: sunomidi_stemscribe analyze FILE",
                ) from exc
            if isinstance(payload, dict) and "tempo" in payload:
                return payload
    if analysis is not None:
        # No sidecar yet: build the same payload the analysis stage would, so
        # the file keeps one schema from M2 to M6.
        return _base_payload(analysis, song=Path(project.name))
    raise ExportError(
        f"нет {project / META_NAME}: темп и размер неизвестны",
        hint="сначала выполните анализ: sunomidi_stemscribe analyze FILE",
    )


def _meta_candidates(project: Path, analysis: AnalysisResult | None) -> list[Path]:
    """Sidecars to try, in order of authority."""
    candidates = [project / META_NAME]
    if analysis is not None and analysis.meta_path is not None:
        candidates.append(Path(analysis.meta_path))
    return candidates


def _base_payload(analysis: AnalysisResult, *, song: Path) -> dict[str, Any]:
    """``analysis_payload`` for an :class:`AnalysisResult` (no sha256 available)."""
    numerator, denominator = analysis.time_signature
    result = RhythmResult(
        bpm=analysis.bpm,
        bpm_mean=analysis.bpm_mean,
        meter=numerator,
        downbeats=list(analysis.downbeats),
        beats=list(analysis.beats),
        key_root=analysis.key.tonic,
        key_mode=analysis.key.mode,
        key_confidence=analysis.key.confidence,
        duration=analysis.duration,
    )
    payload = analysis_payload(
        result,
        song=Path(song),
        sha256="",
        size=0,
        device="cpu",
        elapsed_s=0.0,
    )
    # A metre like 6/8 keeps its denominator through RhythmResult; anything the
    # helper cannot express is written back verbatim.
    payload["tempo"]["time_signature"] = [int(numerator), int(denominator)]
    return payload


def _payload_bpm(payload: Mapping[str, Any]) -> float:
    """Tempo from a meta payload, with the 120 BPM fallback the CLI uses."""
    try:
        bpm = float(payload["tempo"]["bpm"])
    except (KeyError, TypeError, ValueError):
        return DEFAULT_BPM
    return bpm if bpm > 0 else DEFAULT_BPM


def _payload_bpm_mean(payload: Mapping[str, Any]) -> float | None:
    """Mean tempo from a meta payload; ``None`` when the sidecar predates it."""
    try:
        value = float(payload["tempo"]["bpm_mean"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if value > 0 else None


def _payload_beats(payload: Mapping[str, Any]) -> list[float]:
    """Beat times from a meta payload; empty when the analysis found none."""
    try:
        return [float(value) for value in payload["tempo"]["beats"]]
    except (KeyError, TypeError, ValueError):
        return []


def _payload_time_signature(payload: Mapping[str, Any]) -> tuple[int, int]:
    """Metre from a meta payload, as ``(numerator, denominator)``."""
    try:
        value = payload["tempo"]["time_signature"]
        numerator, denominator = int(value[0]), int(value[1])
    except (KeyError, IndexError, TypeError, ValueError):
        return DEFAULT_TIME_SIGNATURE
    if not (1 <= numerator <= 32 and 1 <= denominator <= 32):
        return DEFAULT_TIME_SIGNATURE
    return numerator, denominator


def _payload_downbeats(payload: Mapping[str, Any]) -> list[float]:
    """Downbeat times from a meta payload; empty when the analysis found none."""
    try:
        return [float(value) for value in payload["tempo"]["downbeats"]]
    except (KeyError, TypeError, ValueError):
        return []


def _default_midi_path(project: Path, payload: Mapping[str, Any]) -> Path:
    """``<project>/midi/<song>.mid``, named after the mix the project came from."""
    source = payload.get("source", {})
    name = source.get("file") if isinstance(source, Mapping) else None
    stem = Path(str(name)).stem if name else project.name
    return project / MIDI_DIR_NAME / f"{slugify(stem)}.mid"


def _relative(path: Path, project: Path) -> str:
    """Path relative to the project folder, POSIX style, for ``meta.json``."""
    try:
        return path.resolve().relative_to(project.resolve()).as_posix()
    except ValueError:
        return str(path)


def _count_by_stem(notes: Sequence[NoteEvent]) -> dict[str, int]:
    """Accepted notes per stem, in the order the stems appear."""
    counts: dict[str, int] = {}
    for note in notes:
        counts[note.stem or "track"] = counts.get(note.stem or "track", 0) + 1
    return counts


__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "DRUM_CHANNEL",
    "DriftReport",
    "ExportResult",
    "GM_PROGRAMS",
    "SPLIT_PROGRAMS",
    "TempoMark",
    "TrackInfo",
    "base_stem",
    "dumps_meta",
    "export",
    "free_channels",
    "measure_drift",
    "meta_payload",
    "ordered_stems",
    "program_for",
    "tempo_map",
    "write_meta",
]
