"""Stage 1 — source separation (M1).

The mix is split into drums / bass / other / vocals with demucs and the drum
stem is optionally split further into kick / snare / toms / hi-hat / cymbals,
because a single "drums" MIDI track turns into mush.

Nothing here imports torch or demucs at module level: the import happens
inside the stage function so the package stays importable on a bare Python.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import DRUM_STEMS, Settings
from .errors import NotImplementedStep

ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class Stem:
    """One separated audio source."""

    name: str
    #: written wav file; ``None`` while the stage is a stub.
    path: Path | None = None
    sample_rate: int = 44_100
    #: separation quality in dB if the model reports it, else ``None``.
    sdr: float | None = None


@dataclass(slots=True)
class SeparationResult:
    """Outcome of the separation stage for one song."""

    song: Path
    stems: list[Stem] = field(default_factory=list)
    #: whether the result came from the on-disk cache instead of the model.
    cached: bool = False

    def by_name(self, name: str) -> Stem:
        """Return the stem called ``name`` or raise :class:`KeyError`."""
        for stem in self.stems:
            if stem.name == name:
                return stem
        raise KeyError(name)

    def names(self) -> list[str]:
        """Names of all stems, in model order."""
        return [stem.name for stem in self.stems]


def separate_stems(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> SeparationResult:
    """Split ``song`` into the four base stems with demucs.

    TODO(M1): load demucs lazily, run on ``settings.device`` with
    ``settings.jobs`` workers, write ``<out>/<song>/stems/<name>.wav`` at
    ``settings.sample_rate``, key the result on the sha256 of the input file,
    and report progress through ``progress``.
    """
    raise NotImplementedStep("separation", "M1")


def separate_drums(
    drums: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[Stem]:
    """Split the drum stem into :data:`~stemscribe.config.DRUM_STEMS`.

    TODO(M3): run the drum separator, reuse the same cache key as
    :func:`separate_stems`, fall back to the unsplit stem when the model is
    unavailable so the pipeline never hard-fails on drums.
    """
    raise NotImplementedStep("drum separation", "M3")


def drum_stem_names() -> tuple[str, ...]:
    """Return the drum pieces this stage will produce once implemented."""
    return DRUM_STEMS
