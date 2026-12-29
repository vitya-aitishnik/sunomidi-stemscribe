"""Stage 3 — stems to note events (M3 drums, M4 melodic).

Transcription is chosen per stem type, not with one model for everything:
monophonic stems (bass, vocals, lead) go through a single-line model plus a
"one note at a time" rule, polyphonic stems (piano, guitars) through a
multi-instrument model, and drums through onset detection on the drum stem
with a GM drum map (M3 — see :mod:`stemscribe.drums`).

A stage that is only half implemented must not throw away the half that works,
so :func:`transcribe_stems` returns what it could transcribe and lists the rest
in :attr:`TranscriptionResult.pending` with the milestone that will fill it in.
The pipeline turns that into ``RunReport.blocked``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .config import Settings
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
    #: (vocals: the owner sings them himself, PLAN.md intro).
    skipped: dict[str, str] = field(default_factory=dict)
    #: stem name -> error message, for stems that failed on their own.  One
    #: broken stem must not cost the tracks that already worked.
    failed: dict[str, str] = field(default_factory=dict)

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
    ``stemscribe melodic`` command needs: the drum track is already M3's job.

    ``predictor`` is passed down to basic-pitch; the tests inject a fake so that
    no model is loaded.
    """
    result = TranscriptionResult(song_stem_names=tuple(separation.names()))
    for stem in separation.stems:
        if stem.name in DRUM_STEM_NAMES:
            if not include_drums:
                continue
            result.notes.extend(transcribe_drums(stem, settings, progress=progress))
            result.models[stem.name] = "onsets+spectral-classifier"
            continue
        if stem.name in VOCAL_STEM_NAMES:
            result.skipped[stem.name] = VOCALS_SKIPPED_REASON
            continue
        if stem.name in MONOPHONIC_STEM_NAMES:
            run_one = transcribe_monophonic
        else:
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


def transcribe_drums(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Onset detection on the drum stem, mapped to GM drum notes (M3).

    Thin delegate to :func:`stemscribe.drums.transcribe_drums`: the import is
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

    basic-pitch plus the monophonic rule of :mod:`stemscribe.melodic`: one note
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
