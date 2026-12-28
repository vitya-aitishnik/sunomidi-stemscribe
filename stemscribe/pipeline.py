"""Pipeline orchestrator: analyze -> separate -> transcribe -> velocity -> export.

The orchestrator owns ordering, caching decisions and progress reporting.
Every real stage lives in its own module and is imported here as a plain
function, which keeps the stages independently testable and lets the GUI call
them one by one (M7).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import SUPPORTED_EXTENSIONS, Settings
from .errors import UsageError
from .export import ExportResult, export_song
from .rhythm import AnalysisResult, estimate_rhythm
from .separation import SeparationResult, separate_drums, separate_stems
from .transcription import NoteEvent, TranscriptionResult, transcribe_stems
from .velocity import apply_velocity_calibration, filter_harmonics, resolve_conflicts

ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class RunReport:
    """Everything one ``stemscribe run`` produced."""

    song: Path
    out_dir: Path
    analysis: AnalysisResult
    separation: SeparationResult
    transcription: TranscriptionResult
    exported: ExportResult
    elapsed_s: float = 0.0
    #: stage -> seconds, filled in as the run progresses.
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def notes(self) -> list[NoteEvent]:
        """All note events, rejected ones included."""
        return self.transcription.notes

    @property
    def kept_notes(self) -> list[NoteEvent]:
        """Note events that survived conflict resolution."""
        return [note for note in self.transcription.notes if not note.rejected]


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
        """Tempo, beat grid, downbeats and tonality of the full mix (M2)."""
        path = self.validate_song(song)
        self._notify("анализ темпа, сетки и тональности")
        return estimate_rhythm(path, self.settings, progress=self._progress)

    def separate(self, song: Path) -> SeparationResult:
        """Split the mix into stems and, optionally, split the drums (M1/M3)."""
        path = self.validate_song(song)
        self._notify("разделение микса на стемы")
        result = separate_stems(path, self.settings, progress=self._progress)
        if self.settings.split_drums and "drums" in result.names():
            self._notify("разделение барабанов на kick/snare/hihat")
            result.stems.extend(
                separate_drums(result.by_name("drums"), self.settings, progress=self._progress)
            )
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

    def run(self, song: Path) -> RunReport:
        """Run the whole pipeline for one song and return a report."""
        path = self.validate_song(song)
        started = time.perf_counter()
        timings: dict[str, float] = {}

        stage_started = time.perf_counter()
        analysis = self.analyze(path)
        timings["analyze"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        separation = self.separate(path)
        timings["separate"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        transcription = self.transcribe(path, separation)
        timings["transcribe"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        transcription.notes = self.refine(transcription.notes)
        timings["refine"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        exported = self.export(path, analysis, transcription.notes)
        timings["export"] = time.perf_counter() - stage_started

        elapsed = time.perf_counter() - started
        self._notify(f"готово за {elapsed:.1f} с")
        return RunReport(
            song=path,
            out_dir=self.settings.song_dir(path),
            analysis=analysis,
            separation=separation,
            transcription=transcription,
            exported=exported,
            elapsed_s=elapsed,
            timings=timings,
        )
