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

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from .config import SUPPORTED_EXTENSIONS, Settings
from .errors import NotImplementedStep, UsageError
from .export import ExportResult, export_song
from .rhythm import AnalysisResult, estimate_rhythm
from .separation import SeparationResult, separate_drums, separate_stems
from .transcription import NoteEvent, TranscriptionResult, transcribe_stems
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
        """Turn every stem into note events (M3/M4)."""
        self._notify("транскрипция стемов в ноты")
        return transcribe_stems(separation, self.settings, progress=self._progress)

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
