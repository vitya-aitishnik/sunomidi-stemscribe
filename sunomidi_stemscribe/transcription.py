"""Stage 3 — stems to note events (M3 drums, M4 melodic).

Transcription is chosen per stem type, not with one model for everything:
monophonic stems (bass, vocals, lead) go through a single-line model plus a
"one note at a time" rule, polyphonic stems (piano, guitars) through a
multi-instrument model, and drums through onset detection on the drum stem
with a GM drum map (M3 — see :mod:`sunomidi_stemscribe.drums`).

A stage that is only half implemented must not throw away the half that works,
so :func:`transcribe_stems` returns what it could transcribe and lists the rest
in :attr:`TranscriptionResult.pending` with the milestone that will fill it in.
The pipeline turns that into ``RunReport.blocked``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .config import Settings, StemGateSettings
from .errors import TranscriptionError
from .separation import SeparationResult, Stem

ProgressCallback = Callable[[str], None]

#: Stems the M3 drum classifier handles; the split pieces are M5 material.
DRUM_STEM_NAMES: tuple[str, ...] = ("drums",)

#: Stems that are never transcribed: the owner sings them himself, so the vocal
#: stem is only the thing to subtract (PLAN.md, intro).
VOCAL_STEM_NAMES: tuple[str, ...] = ("vocals", "vocal")

#: Stems that must play one note at a time (M4 rule); everything else that is
#: not a drum or a vocal is treated as polyphonic.
MONOPHONIC_STEM_NAMES: tuple[str, ...] = ("bass", "lead")

#: Russian reason written into :attr:`TranscriptionResult.skipped` for vocals.
VOCALS_SKIPPED_REASON: str = "вокал не транскрибируется: владелец поёт сам"

#: Provenance string written into ``meta.json`` for every melodic stem.
MELODIC_MODEL: str = "basic-pitch-onnx"

#: Level reported for a file that is digital silence: ``log10(0)`` is not a
#: number, and ``-Infinity`` is not valid JSON, so the sidecar gets this floor.
SILENCE_DB: Final[float] = -120.0


@dataclass(slots=True, frozen=True)
class StemLevel:
    """How loud a whole stem file is: RMS in dBFS and absolute peak in ``0..1``.

    The two numbers answer different questions.  RMS says whether the stem
    carries music at all; peak says whether anything was ever played.  A stem of
    one loud click has the second without the first, and a stem of steady bleed
    has the first without the second — hence both are checked.
    """

    rms_db: float
    peak: float

    def as_text(self) -> str:
        """``RMS -56.1 дБ, peak 0.065`` — the numbers as the warning shows them."""
        return f"RMS {self.rms_db:.1f} дБ, peak {self.peak:.3f}"

    def as_dict(self) -> dict[str, float]:
        """Plain dictionary for the sidecars."""
        return {"rms_db": round(self.rms_db, 2), "peak": round(self.peak, 4)}


@dataclass(slots=True)
class NoteEvent:
    """One transcribed note, before conflict resolution and calibration."""

    pitch: int
    start: float
    end: float
    #: MIDI velocity as estimated by the model, before calibration.
    velocity: int = 90
    #: model confidence in ``0..1``; exported to ``meta.json`` and CC11.
    confidence: float = 1.0
    #: name of the stem the note came from.
    stem: str = ""
    #: set by the conflict resolver when the note was dropped.
    rejected: bool = False
    reject_reason: str = ""
    #: raw model amplitude in ``0..1``; the M4 velocity is derived from it and
    #: the value itself goes to the sidecar so calibration can be replayed.
    amplitude: float = 0.0
    #: marks that keep a note in the track without hiding it, e.g.
    #: ``above_register`` for a bass note above C4.
    flags: tuple[str, ...] = ()
    #: measured band energy at the attack, in dB (M5); ``None`` until measured
    #: or when the stem has no audio to measure (percussion, missing file).
    energy_db: float | None = None
    #: energy lead of this note over the duplicate it beat, in dB (M5).
    duplicate_margin_db: float | None = None
    #: strongest sub-harmonic found at the same onset, as a linear energy
    #: ratio to this note (M5); ``0.0`` when there is none.
    harmonic_ratio: float = 0.0
    #: transcriber certainty before M5 mixed in its own evidence; kept so that
    #: confidence can be recomputed without multiplying the same factors twice.
    model_confidence: float | None = None

    @property
    def duration(self) -> float:
        """Note length in seconds."""
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class TranscriptionResult:
    """Notes per stem plus the per-stem model that produced them."""

    song_stem_names: tuple[str, ...] = ()
    notes: list[NoteEvent] = field(default_factory=list)
    #: stem name -> model identifier, for ``meta.json`` provenance.
    models: dict[str, str] = field(default_factory=dict)
    #: stem name -> milestone, for the stems this stage could not handle yet.
    pending: dict[str, str] = field(default_factory=dict)
    #: stem name -> reason, for the stems that are deliberately not transcribed
    #: (vocals: the owner sings them himself, PLAN.md intro) and for the stems
    #: the gate found empty.
    skipped: dict[str, str] = field(default_factory=dict)
    #: stem name -> measured level, for the stems the gate skipped; a skipped
    #: vocal has no level because it is not read at all.
    levels: dict[str, StemLevel] = field(default_factory=dict)
    #: stem name -> error message, for stems that failed on their own.  One
    #: broken stem must not cost the tracks that already worked.
    failed: dict[str, str] = field(default_factory=dict)

    def skipped_payload(self) -> dict[str, dict[str, Any]]:
        """Skipped stems with their reason and, when measured, their level.

        The sidecars (``humanize.json``, ``meta.json``) take this block as is:
        an empty stem then says *why* it has no track — ``стем пуст (RMS -56.1
        дБ, peak 0.065), пропущен`` — instead of vanishing without a trace.
        """
        payload: dict[str, dict[str, Any]] = {}
        for stem, reason in self.skipped.items():
            entry: dict[str, Any] = {"reason": reason}
            level = self.levels.get(stem)
            if level is not None:
                entry.update(level.as_dict())
            payload[stem] = entry
        return payload

    def by_stem(self) -> dict[str, list[NoteEvent]]:
        """Group notes by stem name, preserving order."""
        grouped: dict[str, list[NoteEvent]] = {}
        for note in self.notes:
            grouped.setdefault(note.stem, []).append(note)
        return grouped

    def counts(self) -> dict[str, int]:
        """Number of accepted notes per stem, for the CLI summary."""
        return {
            stem: len([note for note in notes if not note.rejected])
            for stem, notes in self.by_stem().items()
        }


def transcribe_stems(
    separation: SeparationResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    predictor: Callable[[object], object] | None = None,
    include_drums: bool = True,
) -> TranscriptionResult:
    """Transcribe every stem of ``separation``.

    Routing follows PLAN.md section 2 and is chosen per stem, not per song:
    drums through the M3 classifier, bass and lead as single lines, everything
    else (``other``, ``piano``, ``guitar``) polyphonically, and ``vocals`` not at
    all — they land in :attr:`TranscriptionResult.skipped` with the reason, not
    in :attr:`TranscriptionResult.pending`, because nothing is missing there.
    ``include_drums=False`` leaves the drum stem alone, which is what the M4
    ``sunomidi_stemscribe melodic`` command needs: the drum track is already M3's job.

    Before any model runs, every stem is measured (:func:`measure_stem`) and a
    stem below either floor of :class:`~sunomidi_stemscribe.config.StemGateSettings` is
    skipped with ``стем пуст (RMS …, peak …), пропущен`` instead of paying for a
    full pass that would end in an empty track.  That is what the 6-source model
    needs: it always returns ``piano`` and ``guitar``, and a mix without a piano
    gets a ``piano`` source of digital silence.  A stem that cannot be read is
    *not* judged empty — the transcriber reports it with its own hint.

    ``predictor`` is passed down to basic-pitch; the tests inject a fake so that
    no model is loaded. Пока ``predictor`` передан, бас тоже идёт через него:
    это точка подмены мелодической модели, и подменять половину пути странно.
    Настоящий прогон (``predictor=None``) ведёт бас по основному тону.
    """
    result = TranscriptionResult(song_stem_names=tuple(separation.names()))
    for stem in separation.stems:
        if stem.name in VOCAL_STEM_NAMES:
            result.skipped[stem.name] = VOCALS_SKIPPED_REASON
            continue
        if stem.name in DRUM_STEM_NAMES and not include_drums:
            continue
        level = measure_stem(stem.path)
        if level is not None and is_empty_stem(level, settings.gate):
            result.skipped[stem.name] = empty_stem_reason(level)
            result.levels[stem.name] = level
            continue
        if stem.name in DRUM_STEM_NAMES:
            notes, model = transcribe_drum_stem(stem, settings, progress=progress)
            result.notes.extend(notes)
            result.models[stem.name] = model
            continue
        if stem.name in MONOPHONIC_STEM_NAMES:
            if stem.name == "bass" and settings.bass.engine == "pyin" and predictor is None:
                from .bass import transcribe_bass_f0  # noqa: PLC0415

                if stem.path is None:
                    result.failed[stem.name] = (
                        f"у стема {stem.name!r} нет файла: бас не транскрибируется"
                    )
                    continue
                try:
                    notes = transcribe_bass_f0(stem.path, settings, stem_name=stem.name,
                                               progress=progress)
                except TranscriptionError as exc:
                    result.failed[stem.name] = str(exc)
                    continue
                result.notes.extend(notes)
                result.models[stem.name] = "pyin+onsets"
                continue
            run_one = transcribe_monophonic
        else:
            # ``other``, ``piano`` and ``guitar``: chords are legitimate on these
            # stems, so no one-note rule — basic-pitch with its own polyphony.
            run_one = transcribe_polyphonic
        try:
            notes = run_one(stem, settings, progress=progress, predictor=predictor)
        except TranscriptionError as exc:
            # One unreadable stem must not throw away the tracks that worked:
            # the report keeps the failure and the pipeline shows it.
            result.failed[stem.name] = str(exc)
            continue
        result.notes.extend(notes)
        result.models[stem.name] = MELODIC_MODEL
    return result


def transcribe_drum_stem(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[list[NoteEvent], str]:
    """Один барабанный стем нужным движком: ``(ноты, имя модели)``.

    Одной точкой пользуются и полный конвейер, и отдельная команда ``drums``:
    иначе выбор движка действовал бы только в половине случаев — так и вышло
    на первом прогоне, где команда ушла в правила, а конвейер в модель.
    """
    engine = drum_engine(settings)
    if engine == "adtof":
        from .drums_ml import transcribe_drums_ml  # noqa: PLC0415

        if stem.path is None:
            raise TranscriptionError(
                f"у стема {stem.name!r} нет файла: барабаны не транскрибируются",
                hint="сначала запустите разделение: sunomidi_stemscribe stems <файл>",
            )
        notes = transcribe_drums_ml(stem.path, settings, stem_name=stem.name,
                                    progress=progress)
        return notes, "adtof"
    return transcribe_drums(stem, settings, progress=progress), "onsets+spectral-classifier"


def drum_engine(settings: Settings) -> str:
    """Чем транскрибировать барабаны: ``adtof`` или ``classic``.

    ``auto`` — модель, если пакет установлен, иначе правила: тихий откат здесь
    правильный, потому что без ADTOF конвейер обязан остаться рабочим. Явное
    ``adtof`` отката не делает: если человек попросил модель, а её нет, это
    ошибка, а не другой результат.
    """
    choice = str(settings.drums.engine).strip().lower()
    if choice != "auto":
        return choice
    from .drums_ml import adtof_available  # noqa: PLC0415

    return "adtof" if adtof_available() else "classic"


def measure_stem(path: Path | str | None) -> StemLevel | None:
    """RMS and peak of a whole stem file, or ``None`` when it cannot be read.

    ``None`` means "not measured", never "empty": a missing or broken wav must
    reach the transcriber, which turns it into a failure with the hint the user
    needs.  ``numpy`` and ``soundfile`` are imported here, not at module scope,
    so ``sunomidi_stemscribe --help`` keeps starting on a bare interpreter.
    """
    if path is None:
        return None
    try:
        import numpy  # noqa: PLC0415 - heavy import, kept out of module scope
        import soundfile  # noqa: PLC0415 - heavy import, kept out of module scope

        samples, _rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - missing file, broken wav, no soundfile
        return None
    block = numpy.asarray(samples, dtype=numpy.float64)
    if block.size == 0:
        return StemLevel(rms_db=SILENCE_DB, peak=0.0)
    peak = float(numpy.max(numpy.abs(block)))
    rms = float(numpy.sqrt(numpy.mean(block * block)))
    rms_db = 20.0 * math.log10(rms) if rms > 0.0 else SILENCE_DB
    return StemLevel(rms_db=max(SILENCE_DB, rms_db), peak=peak)


def is_empty_stem(level: StemLevel, settings: StemGateSettings) -> bool:
    """Whether ``level`` sits below either floor of the gate (M4 auto-skip).

    Either floor is enough, because they catch different things: ``peak``
    catches a file of digital silence with a few samples of bleed, ``rms``
    catches a steady noise floor that never gets loud.  Both comparisons are
    strict, so a stem exactly on the floor is still transcribed.
    """
    return level.rms_db < settings.min_rms_db or level.peak < settings.min_peak


def empty_stem_reason(level: StemLevel) -> str:
    """Russian reason written into ``skipped`` and the sidecars for an empty stem."""
    return f"стем пуст ({level.as_text()}), пропущен"


def transcribe_drums(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Onset detection on the drum stem, mapped to GM drum notes (M3).

    Thin delegate to :func:`sunomidi_stemscribe.drums.transcribe_drums`: the import is
    local so this module stays free of numpy/librosa at import time.
    """
    from .drums import transcribe_drums as _transcribe_drums  # noqa: PLC0415

    return _transcribe_drums(stem, settings, progress=progress)


def transcribe_monophonic(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    predictor: Callable[[object], object] | None = None,
) -> list[NoteEvent]:
    """Single-line transcription (``settings.models.mono_transcriber``, M4).

    basic-pitch plus the monophonic rule of :mod:`sunomidi_stemscribe.melodic`: one note
    at a time, the bass register E1..C4 flagged rather than pruned, notes under
    50 ms dropped as debris, velocity from the model amplitude calibrated over
    the song's percentiles.
    """
    from .melodic import transcribe_melodic_stem  # noqa: PLC0415 - keeps numpy out

    return transcribe_melodic_stem(
        stem, settings, monophonic=True, progress=progress, predictor=predictor
    )


def transcribe_polyphonic(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    predictor: Callable[[object], object] | None = None,
) -> list[NoteEvent]:
    """Multi-instrument transcription (``settings.models.poly_transcriber``, M4).

    basic-pitch per stem — MuScriptor stays an offline experiment (CC BY-NC
    weights) and Transkun is the optional solo-piano path, so ``other``,
    ``piano`` and ``guitar`` all go through the same ONNX model here, without
    the monophonic rule: chords are legitimate on these stems.
    """
    from .melodic import transcribe_melodic_stem  # noqa: PLC0415 - keeps numpy out

    return transcribe_melodic_stem(
        stem, settings, monophonic=False, progress=progress, predictor=predictor
    )


def monophonic_stems(names: Sequence[str]) -> list[str]:
    """Which of ``names`` must be transcribed as a single line (M4 rule)."""
    return [name for name in names if name in MONOPHONIC_STEM_NAMES]
