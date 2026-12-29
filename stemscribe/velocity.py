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

from collections.abc import Sequence
from dataclasses import dataclass

from .config import ConflictSettings, Settings, VelocitySettings
from .errors import NotImplementedStep
from .transcription import NoteEvent


def velocity_from_percentiles(
    energies: Sequence[float],
    settings: VelocitySettings | None = None,
) -> list[int]:
    """Map each energy in ``energies`` onto the configured MIDI velocity range.

    The song's own p5 becomes ``min_velocity`` and p95 becomes ``max_velocity``,
    everything outside is clamped.  Percentiles instead of absolute amplitude is
    what keeps a compressed mix and an open mix comparable, and it is the same
    rule for drum attack peaks (M3) and melodic amplitudes (M4), so both stages
    call this one function.

    A song whose energies are all equal (one hit, or a ruler-flat take) has no
    range to calibrate against and gets :attr:`VelocitySettings.fallback_velocity`
    for every note — an honest "no dynamics measured" instead of a fake spread.
    """
    config = settings or VelocitySettings()
    values = [0.0 if energy is None else max(0.0, float(energy)) for energy in energies]
    if not values:
        return []
    low = _percentile(values, config.low_percentile)
    high = _percentile(values, config.high_percentile)
    if high - low <= 0.0:
        return [config.fallback_velocity] * len(values)
    lo, hi = config.min_velocity, config.max_velocity
    velocities: list[int] = []
    for value in values:
        position = (value - low) / (high - low)
        clamped = min(1.0, max(0.0, position))
        velocities.append(int(round(lo + clamped * (hi - lo))))
    return velocities


def _percentile(values: Sequence[float], percent: float) -> float:
    """Linear-interpolated percentile, numpy-free so this module stays cheap."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percent / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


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
