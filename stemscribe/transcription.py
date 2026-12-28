"""Stage 3 — stems to note events (M3 drums, M4 melodic).

Transcription is chosen per stem type, not with one model for everything:
monophonic stems (bass, vocals, lead) go through a single-line model plus a
"one note at a time" rule, polyphonic stems (piano, guitars) through a
multi-instrument model, and drums through onset detection on the split drum
pieces with a GM drum map.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .config import Settings
from .errors import NotImplementedStep
from .separation import SeparationResult, Stem

ProgressCallback = Callable[[str], None]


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

    def by_stem(self) -> dict[str, list[NoteEvent]]:
        """Group notes by stem name, preserving order."""
        grouped: dict[str, list[NoteEvent]] = {}
        for note in self.notes:
            grouped.setdefault(note.stem, []).append(note)
        return grouped


def transcribe_stems(
    separation: SeparationResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> TranscriptionResult:
    """Transcribe every stem of ``separation`` into note events.

    TODO(M3/M4): dispatch on stem type — ``transcribe_drums`` for drums and
    split drum pieces, :func:`transcribe_monophonic` for bass/vocals/lead,
    :func:`transcribe_polyphonic` for other.
    """
    raise NotImplementedStep("stem transcription", "M4")


def transcribe_drums(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Onset detection on a drum piece, mapped to GM drum notes.

    TODO(M3): onsets from spectral flux in the piece's band, velocity from the
    onset peak, pitch fixed by the GM map (kick 36, snare 38, closed hat 42,
    open hat 46, crash 49, ride 51, toms 45/47/50).
    """
    raise NotImplementedStep("drum transcription", "M3")


def transcribe_monophonic(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Single-line transcription (``settings.models.mono_transcriber``).

    TODO(M4): run basic-pitch, then enforce monophony — overlapping notes at
    the same onset keep the strongest, and a note above the stem's register
    ceiling (bass above C4) is dropped or flagged.
    """
    raise NotImplementedStep("monophonic transcription", "M4")


def transcribe_polyphonic(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Multi-instrument transcription (``settings.models.poly_transcriber``).

    TODO(M4): run YourMT3+ (license check first, see PLAN.md risks) and keep
    the per-note instrument assignment for the MIDI export.
    """
    raise NotImplementedStep("polyphonic transcription", "M4")


def monophonic_stems(names: Sequence[str]) -> list[str]:
    """Which of ``names`` must be transcribed as a single line (M4 rule)."""
    monophonic = {"bass", "vocals", "vocal", "lead"}
    return [name for name in names if name in monophonic]
