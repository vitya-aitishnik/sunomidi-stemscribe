"""Stage 6 — one multitrack ``.mid`` per song (M6).

Until now every stage wrote its own file: ``drums.mid``, ``bass.mid``,
``other.mid`` plus ``meta.json``.  This module collects them into the single
result the plan promises (PLAN.md §4, M6): one file that opens in Reaper,
Ableton or FL with one track per stem, GM programs on the right channels, the
tempo and the metre of the song baked in, and the note velocities exactly as M5
left them.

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
  :meth:`stemscribe.pipeline.Pipeline.run` uses: no file is read back, so the
  file cannot disagree with the notes the report talks about.
* no ``notes`` — the per-stem ``.mid`` files already in ``<project>/midi/``.
  This is what ``stemscribe midi`` and the GUI need after a previous run, and
  it keeps the stage usable on its own.

``meta.json`` is **extended, not recreated**: the payload written by the
analysis stage (:func:`stemscribe.rhythm.analysis_payload`) is loaded, the
``export`` block is added, and the file is written back.  The tempo, metre,
beat grid and key keep their original shape, so nothing that reads
``meta.json`` has to learn a second schema.

Heavy imports (``pretty_midi``, ``mido``) stay inside the functions, so
``stemscribe --help`` and the tests that only build payloads stay light.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .config import APP_NAME, APP_VERSION, MIDI_TICKS_PER_BEAT, slugify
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
}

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

    @property
    def total_notes(self) -> int:
        """Notes over every track of the multitrack file."""
        return sum(self.note_counts.values())


# --- public API ---------------------------------------------------------------


def export(
    project_dir: Path | str,
    out_path: Path | str | None = None,
    *,
    notes: Sequence[NoteEvent] | None = None,
    analysis: AnalysisResult | None = None,
    markers: bool = False,
    per_stem: bool = True,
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
        through :func:`stemscribe.rhythm.analysis_payload` instead of inventing
        a second schema.
    markers:
        Write one MIDI marker on the first beat of every bar (M6: optional).
    per_stem:
        Rewrite ``<stem>.mid`` per stem while exporting from ``notes``.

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
    time_signature = _payload_time_signature(payload)
    downbeats = _payload_downbeats(payload)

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
                "сначала транскрипция (stemscribe refine FILE) или проверьте "
                f"{project / MIDI_DIR_NAME}"
            ),
        )

    order = ordered_stems(grouped)
    if notes is not None and per_stem:
        _write_stem_files(project, grouped, bpm)

    midi, tracks, marker_ticks = _build_midi(grouped, order, bpm, time_signature, downbeats)
    target.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(target))
    marker_count = _add_bar_markers(target, marker_ticks) if markers else 0

    # Every file the export leaves behind: the per-stem tracks first, the
    # multitrack last, whatever mix of "written now" and "already there" they are.
    midi_files = _stem_files(project, target)
    midi_files.append(target)

    payload = dict(payload)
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
    )


def ordered_stems(names: Iterable[str]) -> list[str]:
    """Sort stem names into the track order of the multitrack file.

    Percussion goes last (channel 10 either way, but a stable order keeps the
    file comparable between runs), then :data:`STEM_ORDER`, then the rest
    alphabetically.
    """
    order = {name: index for index, name in enumerate(STEM_ORDER)}
    return sorted(
        names,
        key=lambda name: (
            name in PERCUSSION_STEMS,
            order.get(name, len(STEM_ORDER)),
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
    it.  The analysis half is :func:`stemscribe.rhythm.analysis_payload`; this
    function only adds the note summary the export stage reports.
    """
    payload = _base_payload(analysis, song=Path(song))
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
                "сначала транскрипция (stemscribe refine FILE) или запустите "
                "полный stemscribe run FILE"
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
    from .melodic import write_melodic_midi  # noqa: PLC0415 - melodic imports GM_PROGRAMS

    midi_dir = project / MIDI_DIR_NAME
    written: dict[str, Path] = {}
    for name, notes in grouped.items():
        target = midi_dir / f"{name}.mid"
        if name in PERCUSSION_STEMS:
            written[name] = write_drum_midi(notes, target, bpm=bpm)
        else:
            written[name] = write_melodic_midi(notes, target, bpm=bpm, name=name)
    return written


def _stem_files(project: Path, target: Path) -> list[Path]:
    """Per-stem files already on disk, for the CLI summary."""
    midi_dir = project / MIDI_DIR_NAME
    if not midi_dir.is_dir():
        return []
    resolved = target.resolve()
    return [path for path in sorted(midi_dir.glob("*.mid")) if path.resolve() != resolved]


# --- MIDI ---------------------------------------------------------------------


def _build_midi(
    grouped: Mapping[str, list[NoteEvent]],
    order: Sequence[str],
    bpm: float,
    time_signature: tuple[int, int],
    downbeats: Sequence[float],
) -> tuple[Any, list[TrackInfo], list[tuple[int, str]]]:
    """Build the multitrack file: tempo, metre, one named track per stem.

    Returns the ``pretty_midi.PrettyMIDI`` object, the per-track numbers and the
    bar marker ticks (empty when the song has no downbeats).
    """
    pretty_midi = _pretty_midi()
    melodic = [name for name in order if name not in PERCUSSION_STEMS]
    channels = free_channels(len(melodic))
    numerator, denominator = time_signature

    midi = pretty_midi.PrettyMIDI(
        resolution=MIDI_TICKS_PER_BEAT,
        initial_tempo=bpm if bpm > 0 else DEFAULT_BPM,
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
        program = GM_PROGRAMS.get(name, 0)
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

    marker_ticks = [
        (int(midi.time_to_tick(float(time_s))), str(bar))
        for bar, time_s in enumerate(downbeats, start=1)
    ]
    return midi, tracks, marker_ticks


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
                    hint="перезапустите анализ: stemscribe analyze FILE",
                ) from exc
            if isinstance(payload, dict) and "tempo" in payload:
                return payload
    if analysis is not None:
        # No sidecar yet: build the same payload the analysis stage would, so
        # the file keeps one schema from M2 to M6.
        return _base_payload(analysis, song=Path(project.name))
    raise ExportError(
        f"нет {project / META_NAME}: темп и размер неизвестны",
        hint="сначала выполните анализ: stemscribe analyze FILE",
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
    "ExportResult",
    "GM_PROGRAMS",
    "TrackInfo",
    "dumps_meta",
    "export",
    "free_channels",
    "meta_payload",
    "ordered_stems",
    "write_meta",
]
