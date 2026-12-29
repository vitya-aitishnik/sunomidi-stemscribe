"""Pipeline orchestrator: analyze -> separate -> transcribe -> velocity -> export.

The orchestrator owns ordering, caching decisions and progress reporting.
Every real stage lives in its own module and is imported here as a plain
function, which keeps the stages independently testable and lets the GUI call
them one by one (M7).

A stage that is still a placeholder raises
:class:`~stemscribe.errors.NotImplementedStep`; the orchestrator records it in
:attr:`RunReport.blocked` and carries on with the stages that do not depend on
it, so ``stemscribe run`` produces the stems (M1) even while transcription
(M3/M4) and export (M6) are stubs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from .config import SUPPORTED_EXTENSIONS, Settings
from .drums import DRUM_MIDI_NAME, drum_counts, write_drum_midi
from .errors import NotImplementedStep, UsageError
from .export import ExportResult, export_song
from .melodic import MelodicSummary, summarize, write_melodic_midi, write_melodic_notes_json
from .rhythm import AnalysisResult, estimate_rhythm
from .separation import SeparationResult, separate_drums, separate_stems
from .transcription import (
    DRUM_STEM_NAMES,
    VOCAL_STEM_NAMES,
    NoteEvent,
    TranscriptionResult,
    transcribe_drums,
    transcribe_stems,
)
from .velocity import apply_velocity_calibration, filter_harmonics, resolve_conflicts

ProgressCallback = Callable[[str], None]

_T = TypeVar("_T")


@dataclass(slots=True)
class RunReport:
    """Everything one ``stemscribe run`` produced.

    Stages that are not implemented yet leave their field ``None`` and appear in
    :attr:`blocked` with the milestone that will fill them in.
    """

    song: Path
    out_dir: Path
    analysis: AnalysisResult | None = None
    separation: SeparationResult | None = None
    transcription: TranscriptionResult | None = None
    exported: ExportResult | None = None
    elapsed_s: float = 0.0
    #: stage -> seconds, filled in as the run progresses.
    timings: dict[str, float] = field(default_factory=dict)
    #: stage -> milestone, for the stages that are still placeholders.
    blocked: dict[str, str] = field(default_factory=dict)

    @property
    def notes(self) -> list[NoteEvent]:
        """All note events, rejected ones included."""
        return self.transcription.notes if self.transcription is not None else []

    @property
    def kept_notes(self) -> list[NoteEvent]:
        """Note events that survived conflict resolution."""
        return [note for note in self.notes if not note.rejected]

    @property
    def ready(self) -> bool:
        """Whether every stage of the pipeline ran."""
        return not self.blocked


@dataclass(slots=True)
class DrumRunReport:
    """What ``stemscribe drums`` produced for one song (M3)."""

    song: Path
    out_dir: Path
    separation: SeparationResult | None = None
    notes: list[NoteEvent] = field(default_factory=list)
    midi_path: Path | None = None
    #: drum kind -> accepted note count.
    counts: dict[str, int] = field(default_factory=dict)
    #: tempo written into the MIDI file; 120 when no analysis was available.
    bpm: float = 120.0
    elapsed_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class MelodicRunReport:
    """What ``stemscribe melodic`` produced for one song (M4)."""

    song: Path
    out_dir: Path
    separation: SeparationResult | None = None
    #: stem name -> its notes, rejected and flagged ones included.
    notes: dict[str, list[NoteEvent]] = field(default_factory=dict)
    #: stem name -> counts, pitch range and velocity spread.
    summaries: dict[str, MelodicSummary] = field(default_factory=dict)
    #: stem name -> written ``.mid`` file.
    midi_paths: dict[str, Path] = field(default_factory=dict)
    #: stem name -> per-note sidecar with flags, confidence and amplitude.
    notes_json: dict[str, Path] = field(default_factory=dict)
    #: stem name -> why it was left alone (vocals, drums).
    skipped: dict[str, str] = field(default_factory=dict)
    #: model names, for provenance next to the drum track.
    models: dict[str, str] = field(default_factory=dict)
    bpm: float = 120.0
    elapsed_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def total_notes(self) -> int:
        """Accepted notes over every melodic stem."""
        return sum(summary.accepted for summary in self.summaries.values())


class Pipeline:
    """Runs the stages in the order fixed by PLAN.md section 2."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._progress = progress

    # --- helpers ---------------------------------------------------------------

    def _notify(self, message: str) -> None:
        if self._progress is not None:
            self._progress(message)

    def validate_song(self, song: Path) -> Path:
        """Check that ``song`` is a usable input file and return its path."""
        path = Path(song).expanduser()
        if not path.exists():
            raise UsageError(f"input file not found: {path}")
        if not path.is_file():
            raise UsageError(f"input is not a file: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UsageError(f"unsupported format {path.suffix!r}; expected one of {supported}")
        return path

    # --- stages ----------------------------------------------------------------

    def analyze(self, song: Path) -> AnalysisResult:
        """Tempo, beat grid, downbeats, tonality and ``meta.json`` (M2).

        The sidecar is written to ``<out>/<song>/meta.json`` inside the stage,
        so the result carries its own ``meta_path`` and the CLI can point at it.
        """
        path = self.validate_song(song)
        self._notify("анализ темпа, сетки и тональности")
        return estimate_rhythm(path, self.settings, progress=self._progress)

    def separate(self, song: Path) -> SeparationResult:
        """Split the mix into stems and, optionally, split the drums (M1/M3)."""
        path = self.validate_song(song)
        self._notify("разделение микса на стемы")
        result = separate_stems(path, self.settings, progress=self._progress)
        if self.settings.split_drums and "drums" in result.names():
            try:
                self._notify("разделение барабанов на kick/snare/hihat")
                result.stems.extend(
                    separate_drums(result.by_name("drums"), self.settings, progress=self._progress)
                )
            except NotImplementedStep as exc:
                # Drum splitting is an optional improvement (M3): the unsplit
                # drums stem stays usable, so this must not fail the stage.
                self._notify(f"дробление барабанов пропущено: {exc}")
        return result

    def transcribe(self, song: Path, separation: SeparationResult) -> TranscriptionResult:
        """Turn every stem into note events (M3 drums, M4 melodic)."""
        self._notify("транскрипция стемов в ноты")
        result = transcribe_stems(separation, self.settings, progress=self._progress)
        for stem, milestone in result.pending.items():
            self._notify(f"стем {stem}: транскрипция появится на этапе {milestone}")
        for stem, reason in result.skipped.items():
            self._notify(f"стем {stem}: пропущен — {reason}")
        for stem, reason in result.failed.items():
            self._notify(f"стем {stem}: не транскрибирован — {reason}")
        return result

    def drums_to_midi(self, song: Path) -> DrumRunReport:
        """Full drum path: stems (from cache when possible) -> notes -> MIDI.

        This is the M3 deliverable on its own, without the melodic transcription
        (M4), the velocity/conflict stage (M5) and the multitrack export (M6):
        the drum track needs none of them, and the owner wants a ``drums.mid``
        to check against the song now.
        """
        path = self.validate_song(song)
        started = time.perf_counter()
        report = DrumRunReport(song=path, out_dir=self.settings.song_dir(path))

        stage_started = time.perf_counter()
        report.separation = self.separate(path)
        report.timings["separate"] = time.perf_counter() - stage_started

        try:
            drums = report.separation.by_name(DRUM_STEM_NAMES[0])
        except KeyError as exc:  # pragma: no cover - the 4-stem model always has drums
            raise UsageError(
                f"в стемах нет дорожки барабанов: {', '.join(report.separation.names())}"
            ) from exc

        stage_started = time.perf_counter()
        report.notes = transcribe_drums(drums, self.settings, progress=self._progress)
        report.timings["transcribe"] = time.perf_counter() - stage_started
        report.counts = drum_counts(report.notes)

        report.bpm = self.cached_bpm(path)
        target = self.settings.midi_dir(path) / DRUM_MIDI_NAME
        self._notify("экспорт барабанов в MIDI")
        report.midi_path = write_drum_midi(report.notes, target, bpm=report.bpm)

        report.elapsed_s = time.perf_counter() - started
        self._notify(
            f"барабаны: {len(report.notes)} нот за {report.elapsed_s:.1f} с, "
            f"MIDI → {report.midi_path}"
        )
        return report

    def melodic_to_midi(self, song: Path) -> MelodicRunReport:
        """Full melodic path: stems -> basic-pitch -> rules -> per-stem MIDI (M4).

        This is the M4 deliverable on its own, the way M3 delivered ``drums.mid``:
        the drum stem is left alone (M3 owns it), vocals are not transcribed at
        all (the owner sings them), and each melodic stem gets its own
        ``<stem>.mid`` with the General MIDI program from
        :data:`stemscribe.export.GM_PROGRAMS`.  The multitrack file, the conflict
        resolver and the harmonic filter stay in M5/M6.
        """
        path = self.validate_song(song)
        started = time.perf_counter()
        report = MelodicRunReport(song=path, out_dir=self.settings.song_dir(path))

        stage_started = time.perf_counter()
        report.separation = self.separate(path)
        report.timings["separate"] = time.perf_counter() - stage_started

        for name in DRUM_STEM_NAMES:
            if name in report.separation.names():
                report.skipped[name] = "барабаны — этап M3, отдельная команда stemscribe drums"

        stage_started = time.perf_counter()
        result = transcribe_stems(
            report.separation,
            self.settings,
            progress=self._progress,
            include_drums=False,
        )
        report.timings["transcribe"] = time.perf_counter() - stage_started
        report.skipped.update(result.skipped)
        report.models = dict(result.models)

        grouped = result.by_stem()
        report.bpm = self.cached_bpm(path)
        for stem, notes in grouped.items():
            if stem in VOCAL_STEM_NAMES:
                continue
            report.notes[stem] = notes
            summary = summarize(
                notes, stem, register=self.settings.melodic.register_of(stem)
            )
            report.summaries[stem] = summary
            target = self.settings.midi_dir(path) / f"{stem}.mid"
            self._notify(f"{stem}: экспорт в MIDI")
            report.midi_paths[stem] = write_melodic_midi(
                notes, target, bpm=report.bpm, name=stem
            )
            report.notes_json[stem] = write_melodic_notes_json(
                notes,
                target.with_suffix(".notes.json"),
                summary=summary,
                bpm=report.bpm,
                model=report.models.get(stem, ""),
            )

        report.elapsed_s = time.perf_counter() - started
        self._notify(
            f"мелодия: {report.total_notes} нот на {len(report.midi_paths)} дорожках "
            f"за {report.elapsed_s:.1f} с"
        )
        return report

    def cached_bpm(self, song: Path) -> float:
        """Tempo from ``meta.json`` if the analysis has already run, else 120.

        Reading the sidecar keeps ``stemscribe drums`` at a few seconds instead
        of re-running the 47-second beat tracker just to set the bar ruler.
        """
        meta = self.settings.meta_path(Path(song).expanduser())
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
            bpm = float(payload["tempo"]["bpm"])
        except (OSError, KeyError, TypeError, ValueError):
            self._notify("темп неизвестен: анализ ещё не запускался, в MIDI ставим 120 BPM")
            return 120.0
        return bpm if bpm > 0 else 120.0

    def refine(self, notes: list[NoteEvent]) -> list[NoteEvent]:
        """Resolve duplicates, drop harmonic ghosts, calibrate velocity (M5)."""
        self._notify("разрешение конфликтов между стемами")
        notes = resolve_conflicts(notes, self.settings, conflicts=self.settings.conflicts)
        self._notify("фильтрация гармонических призраков")
        notes = filter_harmonics(notes, self.settings, conflicts=self.settings.conflicts)
        self._notify("калибровка velocity по перцентилям песни")
        return apply_velocity_calibration(notes, self.settings)

    def export(self, song: Path, analysis: AnalysisResult, notes: list[NoteEvent]) -> ExportResult:
        """Write MIDI files and ``meta.json`` (M6)."""
        self._notify("экспорт MIDI и meta.json")
        return export_song(Path(song).expanduser(), analysis, notes, self.settings)

    # --- full run --------------------------------------------------------------

    def _stage(
        self,
        name: str,
        action: Callable[[], _T],
        *,
        timings: dict[str, float],
        blocked: dict[str, str],
    ) -> _T | None:
        """Run one stage, timing it and recording a placeholder as blocked."""
        started = time.perf_counter()
        try:
            return action()
        except NotImplementedStep as exc:
            blocked[name] = exc.milestone
            milestone = f" (появится на этапе {exc.milestone})" if exc.milestone else ""
            self._notify(f"этап «{name}» ещё не реализован{milestone}")
            return None
        finally:
            timings[name] = time.perf_counter() - started

    def run(self, song: Path) -> RunReport:
        """Run the whole pipeline for one song and return a report.

        Returns a partial report when a later milestone is still a stub; see
        :attr:`RunReport.blocked`.
        """
        path = self.validate_song(song)
        started = time.perf_counter()
        report = RunReport(song=path, out_dir=self.settings.song_dir(path))

        def stage(name: str, action: Callable[[], _T]) -> _T | None:
            return self._stage(name, action, timings=report.timings, blocked=report.blocked)

        report.analysis = stage("analyze", lambda: self.analyze(path))
        report.separation = stage("separate", lambda: self.separate(path))

        if report.separation is not None:
            report.transcription = stage(
                "transcribe", lambda: self.transcribe(path, report.separation)
            )
            if report.transcription is not None:
                for stem, milestone in report.transcription.pending.items():
                    report.blocked[f"transcribe:{stem}"] = milestone

        if report.transcription is not None:
            refined = stage("refine", lambda: self.refine(report.transcription.notes))
            if refined is not None:
                report.transcription.notes = refined

        if report.analysis is not None and report.transcription is not None:
            report.exported = stage(
                "export", lambda: self.export(path, report.analysis, report.transcription.notes)
            )

        report.elapsed_s = time.perf_counter() - started
        if report.ready:
            self._notify(f"готово за {report.elapsed_s:.1f} с")
        else:
            self._notify(f"частично готово за {report.elapsed_s:.1f} с: "
                         f"{', '.join(report.blocked)} ещё не реализовано")
        return report
