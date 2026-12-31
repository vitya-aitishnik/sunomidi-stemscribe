"""Pipeline orchestrator: analyze -> separate -> transcribe -> velocity -> export.

The orchestrator owns ordering, caching decisions and progress reporting.
Every real stage lives in its own module and is imported here as a plain
function, which keeps the stages independently testable and lets the GUI call
them one by one (M7).

A stage that is still a placeholder raises
:class:`~sunomidi_stemscribe.errors.NotImplementedStep`; the orchestrator records it in
:attr:`RunReport.blocked` and carries on with the stages that do not depend on
it, so ``sunomidi_stemscribe run`` produces the stems (M1) even while transcription
(M3/M4) and export (M6) are stubs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .config import SUPPORTED_EXTENSIONS, Settings
from .drums import DRUM_MIDI_NAME, drum_counts, write_drum_midi
from .errors import NotImplementedStep, UsageError
from .export import ExportResult, export
from .humanize import HumanizeStats, humanize as humanize_notes_stage, write_stats
from .melodic import MelodicSummary, summarize, write_melodic_midi, write_melodic_notes_json
from .rhythm import AnalysisResult, estimate_rhythm, rewrite_meta_key
from .separation import SeparationResult, separate_drums, separate_stems
from .transcription import (
    DRUM_STEM_NAMES,
    VOCAL_STEM_NAMES,
    NoteEvent,
    TranscriptionResult,
    transcribe_drum_stem,
    transcribe_stems,
)
from .velocity import (
    PERCUSSION_STEMS,
    refine_notes,
    refine_stats,
    stem_paths,
)

ProgressCallback = Callable[[str], None]

_T = TypeVar("_T")


@dataclass(slots=True)
class RunReport:
    """Everything one ``sunomidi_stemscribe run`` produced.

    Stages that are not implemented yet leave their field ``None`` and appear in
    :attr:`blocked` with the milestone that will fill them in.
    """

    song: Path
    out_dir: Path
    analysis: AnalysisResult | None = None
    separation: SeparationResult | None = None
    transcription: TranscriptionResult | None = None
    #: what the notation cleanup (M5.5) did; ``None`` when it did not run.
    humanize: HumanizeStats | None = None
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
    """What ``sunomidi_stemscribe drums`` produced for one song (M3)."""

    song: Path
    out_dir: Path
    separation: SeparationResult | None = None
    notes: list[NoteEvent] = field(default_factory=list)
    midi_path: Path | None = None
    #: drum kind -> accepted note count.
    counts: dict[str, int] = field(default_factory=dict)
    #: движок, которым сделаны ноты: ``adtof`` или ``onsets+spectral-classifier``.
    model: str = ""
    #: tempo written into the MIDI file; 120 when no analysis was available.
    bpm: float = 120.0
    elapsed_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class MelodicRunReport:
    """What ``sunomidi_stemscribe melodic`` produced for one song (M4)."""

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


@dataclass(slots=True)
class RefineRunReport:
    """What ``sunomidi_stemscribe refine`` produced for one song (M5).

    Keeps both sides of the A/B the plan asks for: ``before`` is what the
    transcribers alone accepted, ``stats`` what survived M5, split by reason.
    """

    song: Path
    out_dir: Path
    separation: SeparationResult | None = None
    #: stem name -> all notes of that stem, rejected ones included.
    notes: dict[str, list[NoteEvent]] = field(default_factory=dict)
    #: accepted notes per stem before M5, for the "before/after" line.
    before: dict[str, int] = field(default_factory=dict)
    #: :func:`sunomidi_stemscribe.velocity.refine_stats` output.
    stats: dict[str, object] = field(default_factory=dict)
    midi_paths: dict[str, Path] = field(default_factory=dict)
    #: stem name -> per-note sidecar with confidence, energy and reasons.
    notes_json: dict[str, Path] = field(default_factory=dict)
    #: written ``refine.json`` with the same numbers as :attr:`stats`.
    stats_path: Path | None = None
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    bpm: float = 120.0
    elapsed_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> int:
        """Accepted notes over every stem after M5."""
        totals = self.stats.get("total") if self.stats else None
        return int(totals["accepted"]) if isinstance(totals, dict) else 0

    @property
    def accepted_before(self) -> int:
        """Accepted notes over every stem before M5."""
        return sum(self.before.values())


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
        result = estimate_rhythm(path, self.settings, progress=self._progress)
        return self._apply_key_override(result)

    def _apply_key_override(self, result: AnalysisResult) -> AnalysisResult:
        """Владелец назвал тональность — она и главная."""
        if not self.settings.key_override:
            return result
        from .rhythm import parse_key  # noqa: PLC0415

        result.key = parse_key(self.settings.key_override)
        self._notify(f"тональность задана вручную: {result.key.label()}")
        return result

    def _key_from_stems(self, separation: SeparationResult) -> None:
        """Пересчитать тональность по гармоническим стемам, если они есть."""
        if not self.settings.key_from_stems or self.settings.key_override:
            return
        from .rhythm import estimate_key_from_stems  # noqa: PLC0415

        harmonic = [
            stem.path
            for stem in separation.stems
            if stem.path is not None
            and stem.name not in VOCAL_STEM_NAMES
            and stem.name not in DRUM_STEM_NAMES
        ]
        if not harmonic:
            return
        try:
            key = estimate_key_from_stems(harmonic, progress=self._progress)
        except Exception as exc:  # noqa: BLE001 - оценка тональности не должна валить прогон
            self._notify(f"тональность по стемам не посчиталась: {exc}")
            return
        self._notify(f"тональность по стемам: {key.label()} ({key.confidence:.2f})")
        return key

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
            self._notify(f"стем {stem}: {reason}")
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
        report.notes, report.model = transcribe_drum_stem(
            drums, self.settings, progress=self._progress
        )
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

    def _write_candidates(self, song: Path, stem: str, report: MelodicRunReport) -> None:
        """Записать ``<stem>.candidates.mid`` рядом с играбельным файлом.

        Кандидаты не заменяют обычный файл: они показывают, что модель слышала,
        и остаются отдельным треком, который владелец разбирает руками.
        """
        from .candidates import CANDIDATE_SUFFIX, candidate_notes  # noqa: PLC0415

        source = report.separation.by_name(stem) if report.separation else None
        if source is None or source.path is None:
            return
        notes = candidate_notes(
            source.path, self.settings, stem_name=stem, progress=self._progress
        )
        if not notes:
            return
        target = self.settings.midi_dir(song) / f"{stem}{CANDIDATE_SUFFIX}.mid"
        self._notify(f"{stem}: кандидатный файл в MIDI")
        report.midi_paths[f"{stem}{CANDIDATE_SUFFIX}"] = write_melodic_midi(
            notes, target, bpm=report.bpm, name=f"{stem}{CANDIDATE_SUFFIX}"
        )

    def melodic_to_midi(self, song: Path) -> MelodicRunReport:
        """Full melodic path: stems -> basic-pitch -> rules -> per-stem MIDI (M4).

        This is the M4 deliverable on its own, the way M3 delivered ``drums.mid``:
        the drum stem is left alone (M3 owns it), vocals are not transcribed at
        all (the owner sings them), and each melodic stem gets its own
        ``<stem>.mid`` with the General MIDI program from
        :data:`sunomidi_stemscribe.export.GM_PROGRAMS`.  The multitrack file, the conflict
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
                report.skipped[name] = "барабаны — этап M3, отдельная команда sunomidi_stemscribe drums"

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
            if self.settings.candidates.enabled:
                self._write_candidates(path, stem, report)

        report.elapsed_s = time.perf_counter() - started
        self._notify(
            f"мелодия: {report.total_notes} нот на {len(report.midi_paths)} дорожках "
            f"за {report.elapsed_s:.1f} с"
        )
        return report

    def cached_bpm(self, song: Path) -> float:
        """Tempo from ``meta.json`` if the analysis has already run, else 120.

        Reading the sidecar keeps ``sunomidi_stemscribe drums`` at a few seconds instead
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

    def refine(
        self,
        notes: list[NoteEvent],
        separation: SeparationResult | None = None,
        *,
        stems: dict[str, Path] | None = None,
    ) -> list[NoteEvent]:
        """Measure energy, resolve duplicates, drop ghosts, calibrate velocity (M5).

        The stem wavs come from ``separation`` when it is given: without audio
        there is nothing to measure in the note's band, and the resolver must not
        invent a winner.  ``stems`` overrides the mapping for callers that keep
        their own files (the GUI, the tests).
        """
        self._notify("M5: energy, дубли, гармоники, velocity, confidence")
        paths = dict(stems) if stems is not None else (
            stem_paths(separation) if separation is not None else None
        )
        return refine_notes(
            notes, self.settings, stems=paths, progress=self._progress
        )

    def refine_to_midi(self, song: Path) -> RefineRunReport:
        """Full M5 path: stems -> notes -> velocity/conflicts -> per-stem MIDI.

        This is the stage's own deliverable, the way ``sunomidi_stemscribe melodic`` was
        M4's: every transcribed stem gets ``<stem>.mid`` plus
        ``<stem>.notes.json`` (confidence, measured energy, reject reason) and
        ``refine.json`` carries the before/after counts.  The multitrack file and
        ``meta.json`` stay with M6.
        """
        path = self.validate_song(song)
        started = time.perf_counter()
        report = RefineRunReport(song=path, out_dir=self.settings.song_dir(path))

        stage_started = time.perf_counter()
        report.separation = self.separate(path)
        report.timings["separate"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        transcription = transcribe_stems(
            report.separation, self.settings, progress=self._progress
        )
        report.timings["transcribe"] = time.perf_counter() - stage_started
        report.skipped = dict(transcription.skipped)
        report.failed = dict(transcription.failed)
        report.models = dict(transcription.models)
        report.before = transcription.counts()

        stage_started = time.perf_counter()
        refined = self.refine(list(transcription.notes), report.separation)
        report.timings["refine"] = time.perf_counter() - stage_started
        report.stats = refine_stats(refined)

        grouped: dict[str, list[NoteEvent]] = {}
        for note in refined:
            grouped.setdefault(note.stem, []).append(note)

        report.bpm = self.cached_bpm(path)
        for stem, notes in sorted(grouped.items()):
            report.notes[stem] = notes
            target = self.settings.midi_dir(path) / f"{stem}.mid"
            self._notify(f"{stem}: экспорт в MIDI (M5)")
            if stem in PERCUSSION_STEMS:
                report.midi_paths[stem] = write_drum_midi(notes, target, bpm=report.bpm)
            else:
                report.midi_paths[stem] = write_melodic_midi(
                    notes, target, bpm=report.bpm, name=stem
                )
            report.notes_json[stem] = write_melodic_notes_json(
                notes,
                target.with_suffix(".notes.json"),
                summary=summarize(
                    notes, stem, register=self.settings.melodic.register_of(stem)
                ),
                bpm=report.bpm,
                model=report.models.get(stem, ""),
            )

        payload = {
            "song": path.name,
            "bpm": round(report.bpm, 3),
            "notes_before": report.before,
            "notes_after": report.accepted,
            **report.stats,
        }
        target = self.settings.midi_dir(path) / "refine.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report.stats_path = target

        report.elapsed_s = time.perf_counter() - started
        self._notify(
            f"M5: {report.accepted_before} нот до, {report.accepted} после; "
            f"без энергии в стеме {report.stats['total']['weak_in_stem']}, "
            f"дублей {report.stats['total']['duplicate']}, "
            f"призраков {report.stats['total']['harmonic']}"
        )
        return report

    def humanize_notes(
        self,
        song: Path,
        notes: list[NoteEvent],
        *,
        analysis: AnalysisResult | None = None,
        quantize: str | None = None,
        quantize_percussion: str | None = None,
        skipped: Mapping[str, Any] | None = None,
    ) -> HumanizeStats:
        """Make the note text playable: merge, min length, min gap, align (M5.5).

        Runs between the velocity stage and the export, because the export is the
        first place where the note text is heard as a whole.  The tempo decides
        every threshold, so it comes from the analysis when available and from
        ``meta.json`` otherwise.  ``humanize.json`` is written next to the per-stem
        files with the counts and the measured offsets, and with ``skipped`` —
        the stems that produced no notes at all — so the sidecar explains what
        the file does not contain.
        """
        path = Path(song).expanduser()
        bpm = analysis.bpm if analysis is not None and analysis.bpm > 0 else self.cached_bpm(path)
        self._notify("нормализация нотного текста: MERGE, MIN_DUR, MIN_GAP, ALIGN")
        stats = humanize_notes_stage(
            notes,
            bpm=bpm,
            analysis=analysis,
            settings=self.settings,
            quantize=quantize,
            quantize_percussion=quantize_percussion,
            skipped=skipped,
            progress=self._progress,
        )
        target = write_stats(stats, self.settings.midi_dir(path) / "humanize.json")
        self._notify(f"счёт нормализации: {target}")
        return stats

    def export(
        self,
        song: Path,
        notes: list[NoteEvent] | None = None,
        *,
        analysis: AnalysisResult | None = None,
        markers: bool = False,
        skipped: Mapping[str, Any] | None = None,
    ) -> ExportResult:
        """Collect every stem into one multitrack MIDI and extend ``meta.json`` (M6).

        ``notes`` are the M5 result; without them the per-stem ``.mid`` files of
        the project are read back, which is what a standalone export after an
        earlier run needs.  ``analysis`` only matters when ``meta.json`` is
        missing: the sidecar is then built from it through the same
        ``analysis_payload`` the analysis stage uses.  ``skipped`` lands in
        ``meta.json`` with the reason, so a stem without a track is explained
        where the tracks are listed.
        """
        path = Path(song).expanduser()
        self._notify("экспорт multitrack MIDI и meta.json")
        result = export(
            self.settings.song_dir(path),
            notes=notes,
            analysis=analysis,
            markers=markers,
            skipped=skipped,
            settings=self.settings,
        )
        self._notify(
            f"MIDI: {result.midi_path} ({result.total_notes} нот на "
            f"{len(result.tracks)} дорожках, {result.size} байт)"
        )
        return result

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

    def _write_candidates_for_run(self, song: Path, report: RunReport) -> None:
        """Кандидатные файлы в полном прогоне: по одному на мелодический стем."""
        from .candidates import CANDIDATE_SUFFIX, candidate_notes  # noqa: PLC0415

        bpm = float(getattr(report.analysis, "bpm", 0.0) or 120.0)
        for stem in report.separation.stems if report.separation else ():
            if stem.name in VOCAL_STEM_NAMES or stem.name in DRUM_STEM_NAMES:
                continue
            if stem.path is None:
                continue
            notes = candidate_notes(stem.path, self.settings, stem_name=stem.name,
                                    progress=self._progress)
            if not notes:
                continue
            target = self.settings.midi_dir(song) / f"{stem.name}{CANDIDATE_SUFFIX}.mid"
            self._notify(f"{stem.name}: кандидатный файл в MIDI")
            write_melodic_midi(notes, target, bpm=bpm, name=f"{stem.name}{CANDIDATE_SUFFIX}")

    def run(self, song: Path, *, markers: bool = False) -> RunReport:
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

        if report.analysis is not None and report.separation is not None:
            key = self._key_from_stems(report.separation)
            if key is not None:
                report.analysis.key = key
                # Сайдкар уже написан по миксу: обновляем его, иначе в meta.json
                # останется одна тональность, а фильтр лада сработает по другой.
                if report.analysis.meta_path is not None:
                    rewrite_meta_key(report.analysis.meta_path, key)

        if report.separation is not None:
            if report.analysis is not None and report.analysis.meta_path is not None:
                # Хэши стемов: если два прогона разошлись, первое расхождение видно
                # здесь, а не по разным числам нот в конце.
                from .hashes import add_meta_hashes, stems_hashes  # noqa: PLC0415

                add_meta_hashes(
                    report.analysis.meta_path, stems=stems_hashes(report.separation.stems)
                )
            report.transcription = stage(
                "transcribe", lambda: self.transcribe(path, report.separation)
            )
            if report.transcription is not None:
                for stem, milestone in report.transcription.pending.items():
                    report.blocked[f"transcribe:{stem}"] = milestone

        if report.transcription is not None:
            refined = stage(
                "refine", lambda: self.refine(report.transcription.notes, report.separation)
            )
            if refined is not None:
                report.transcription.notes = refined
                # The same block goes to both sidecars: humanize.json says why a
                # stem has no notes, meta.json why it has no track.
                skipped = report.transcription.skipped_payload()
                report.humanize = stage(
                    "humanize",
                    lambda: self.humanize_notes(
                        path,
                        report.transcription.notes,
                        analysis=report.analysis,
                        skipped=skipped,
                    ),
                )

        if report.analysis is not None and report.transcription is not None:
            report.exported = stage(
                "export",
                lambda: self.export(
                    path,
                    report.transcription.notes,
                    analysis=report.analysis,
                    markers=markers,
                    skipped=report.transcription.skipped_payload(),
                ),
            )
            if self.settings.candidates.enabled and report.separation is not None:
                stage("candidates", lambda: self._write_candidates_for_run(path, report))

        report.elapsed_s = time.perf_counter() - started
        if report.ready:
            self._notify(f"готово за {report.elapsed_s:.1f} с")
        else:
            self._notify(f"частично готово за {report.elapsed_s:.1f} с: "
                         f"{', '.join(report.blocked)} ещё не реализовано")
        return report
