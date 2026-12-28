"""Stage 2 — tempo, beat grid, downbeats and key (M2).

Rhythm and tonality are estimated on the *full mix*, before separation:
drums and bass give the most reliable grid and a solo stem tends to smear it.
The result feeds the MIDI export (grid, time signature) and ``meta.json``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .errors import NotImplementedStep

ProgressCallback = Callable[[str], None]


@dataclass(slots=True, frozen=True)
class KeyEstimate:
    """Tonic and mode, with a confidence in ``0..1``."""

    tonic: str = "C"
    mode: str = "major"
    confidence: float = 0.0

    def label(self) -> str:
        """Human readable label such as ``"F# minor"``."""
        return f"{self.tonic} {self.mode}"


@dataclass(slots=True)
class AnalysisResult:
    """Tempo, grid and tonality of one song."""

    bpm: float = 0.0
    #: beat positions in seconds, ascending.
    beats: tuple[float, ...] = ()
    #: downbeat positions in seconds, a subset of ``beats``.
    downbeats: tuple[float, ...] = ()
    time_signature: tuple[int, int] = (4, 4)
    key: KeyEstimate = field(default_factory=KeyEstimate)
    #: key changes found inside the song, as ``(time_s, key)`` pairs.
    modulations: tuple[tuple[float, KeyEstimate], ...] = ()
    duration: float = 0.0

    @property
    def beat_period(self) -> float:
        """Seconds per beat, derived from ``bpm`` (``0.0`` when unknown)."""
        return 60.0 / self.bpm if self.bpm > 0 else 0.0


def estimate_rhythm(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> AnalysisResult:
    """Estimate BPM, beat grid, downbeats and time signature of the mix.

    TODO(M2): decode audio with ffmpeg/soundfile at ``settings.sample_rate``,
    run ``settings.models.rhythm_analyzer`` (beat_this) on the full mix, derive
    the time signature from the downbeat pattern, and cache by file hash.
    """
    raise NotImplementedStep("rhythm analysis", "M2")


def estimate_key(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[KeyEstimate, tuple[tuple[float, KeyEstimate], ...]]:
    """Estimate the global key and any modulations.

    TODO(M2): chroma features in ~4 s windows, Krumhansl profiles (or the
    detector named in ``settings.models.key_detector``), then merge adjacent
    windows into segments so modulation is reported at real timestamps.
    """
    raise NotImplementedStep("key detection", "M2")
