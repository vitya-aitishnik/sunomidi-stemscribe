"""Stage 4 — velocity calibration and cross-stem conflict resolution (M5).

The point of the whole project: velocity must reflect the *attack* of the
instrument in its own frequency band, not the loudness of the mix, and a note
must not appear in two stems at once.  Thresholds are read from
:class:`~stemscribe.config.VelocitySettings` and
:class:`~stemscribe.config.ConflictSettings`.

TODO(M5): implement the three stages below, in this order —
``resolve_conflicts`` (drop cross-stem duplicates), ``filter_harmonics``
(drop octave ghosts), ``apply_velocity_calibration`` (p5..p95 -> 30..127).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ConflictSettings, Settings, VelocitySettings
from .errors import NotImplementedStep
from .transcription import NoteEvent


@dataclass(slots=True, frozen=True)
class VelocityCurve:
    """Per-song linear map from measured energy to MIDI velocity."""

    #: energy value that maps to ``min_velocity`` (song p5 by default).
    low_energy: float = 0.0
    #: energy value that maps to ``max_velocity`` (song p95 by default).
    high_energy: float = 1.0
    settings: VelocitySettings = VelocitySettings()

    def velocity_for(self, energy: float) -> int:
        """Map one energy measurement onto the configured MIDI range."""
        span = self.high_energy - self.low_energy
        if span <= 0.0:
            return self.settings.fallback_velocity
        position = (energy - self.low_energy) / span
        clamped = min(1.0, max(0.0, position))
        lo, hi = self.settings.min_velocity, self.settings.max_velocity
        return int(round(lo + clamped * (hi - lo)))


def measure_attack_energy(notes: list[NoteEvent], settings: Settings) -> list[float]:
    """Measure band energy at each note's attack in the note's own stem.

    TODO(M5): short-time spectrum of the stem around ``note.start``, integrate
    the band around ``note.pitch`` (+/- half an octave), normalise by band
    width so loud and quiet instruments compare.
    """
    raise NotImplementedStep("attack energy measurement", "M5")


def build_curve(energies: list[float], settings: VelocitySettings) -> VelocityCurve:
    """Build the p5..p95 velocity curve for one song.

    TODO(M5): percentile over the song, not over absolute amplitude, so a
    compressor-heavy mix still yields a lively velocity spread.
    """
    raise NotImplementedStep("velocity calibration", "M5")


def apply_velocity_calibration(notes: list[NoteEvent], settings: Settings) -> list[NoteEvent]:
    """Return ``notes`` with calibrated velocities and confidences.

    TODO(M5): measure energies, build the curve, rewrite ``velocity`` in place
    (returning a new list), keep the raw energy in the sidecar JSON.
    """
    raise NotImplementedStep("velocity calibration", "M5")


def resolve_conflicts(
    notes: list[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
) -> list[NoteEvent]:
    """Drop duplicate notes that landed in two stems.

    TODO(M5): same pitch with more than ``conflicts.overlap_ratio`` time
    overlap -> keep the stem whose band energy wins by ``energy_margin_db``,
    mark the loser ``rejected=True`` with ``reject_reason="duplicate:<stem>"``.
    """
    raise NotImplementedStep("conflict resolution", "M5")


def filter_harmonics(
    notes: list[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
) -> list[NoteEvent]:
    """Drop octave ghosts produced by harmonics of a lower note.

    TODO(M5): a note whose sub-harmonic (pitch - 12) has a same-onset energy
    above ``conflicts.harmonic_ratio`` is a ghost; flag it instead of deleting
    so M5 A/B testing can compare both variants.
    """
    raise NotImplementedStep("harmonic filtering", "M5")
