"""Settings for the whole pipeline: model names, thresholds and paths.

Everything tunable lives in one dataclass tree so that the CLI, the GUI and
the tests configure the pipeline the same way.  No third-party imports here:
this module must load on a bare interpreter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

APP_NAME: Final[str] = "stemscribe"
APP_VERSION: Final[str] = "0.1.0"

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".mp3", ".wav"})
DEVICES: Final[tuple[str, ...]] = ("auto", "cpu", "cuda", "mps")

#: Stems produced by the base separation model (demucs, 4 sources).
DEFAULT_STEMS: Final[tuple[str, ...]] = ("drums", "bass", "other", "vocals")

#: demucs checkpoints M1 can drive (see docs/model-notes.md section 1).
SEPARATION_MODELS: Final[tuple[str, ...]] = ("htdemucs", "htdemucs_ft", "htdemucs_6s")

#: Extra drum pieces the drum stem is split into when drum separation is on.
DRUM_STEMS: Final[tuple[str, ...]] = ("kick", "snare", "toms", "hihat", "cymbals")

DEFAULT_SAMPLE_RATE: Final[int] = 44_100
MIDI_TICKS_PER_BEAT: Final[int] = 480

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Return a filesystem-safe slug for ``value`` (used for output folders)."""
    slug = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return slug or "song"


@dataclass(slots=True, frozen=True)
class ModelSettings:
    """Identifiers of the models each stage will load (see PLAN.md section 3).

    Names are stored, not imported: M1..M6 pin concrete checkpoints after the
    comparison run, so nothing here may hard-code an import path.
    """

    #: demucs checkpoint for the 4-stem split; ``htdemucs_ft`` is the baseline.
    separator: str = "htdemucs_ft"
    #: drum separator that yields kick/snare/toms/hihat/cymbals.
    drum_separator: str = "drumsep"
    #: monophonic transcriber for bass, vocals and lead lines.
    mono_transcriber: str = "basic-pitch"
    #: polyphonic / multi-instrument transcriber for piano and guitars.
    poly_transcriber: str = "yourmt3"
    #: piano specialist with the best velocity and duration estimates.
    piano_transcriber: str = "transkun-v2"
    #: beat and downbeat tracker run on the full mix.
    rhythm_analyzer: str = "beat_this"
    #: key detector; ``krumhansl`` is the dependency-free fallback.
    key_detector: str = "krumhansl"


@dataclass(slots=True, frozen=True)
class VelocitySettings:
    """Map song percentiles onto a MIDI velocity range.

    PLAN.md: velocity is derived from the attack-band energy, then calibrated
    per song — p5..p95 of the song becomes ``min_velocity``..``max_velocity``
    so a quiet mix and a loud mix produce comparable MIDI.
    """

    low_percentile: float = 5.0
    high_percentile: float = 95.0
    min_velocity: int = 30
    max_velocity: int = 127
    #: velocity used when a note has no usable energy measurement.
    fallback_velocity: int = 90

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_percentile < self.high_percentile <= 100.0:
            raise ValueError(
                "velocity percentiles must satisfy 0 <= low < high <= 100, "
                f"got {self.low_percentile} and {self.high_percentile}"
            )
        if not 1 <= self.min_velocity < self.max_velocity <= 127:
            raise ValueError(
                "velocity range must satisfy 1 <= min < max <= 127, "
                f"got {self.min_velocity} and {self.max_velocity}"
            )
        if not self.min_velocity <= self.fallback_velocity <= self.max_velocity:
            raise ValueError(
                f"fallback velocity {self.fallback_velocity} is outside "
                f"{self.min_velocity}..{self.max_velocity}"
            )


@dataclass(slots=True, frozen=True)
class ConflictSettings:
    """Thresholds for cross-stem conflict resolution and harmonic filtering."""

    #: two notes at the same pitch overlapping more than this are duplicates.
    overlap_ratio: float = 0.70
    #: winner keeps the note when its band energy leads by at least this much.
    energy_margin_db: float = 3.0
    #: a note with a same-onset sub-harmonic above this ratio is a ghost.
    harmonic_ratio: float = 0.60
    #: notes below this confidence are exported but flagged as doubtful.
    min_confidence: float = 0.30

    def __post_init__(self) -> None:
        if not 0.0 < self.overlap_ratio <= 1.0:
            raise ValueError(f"overlap_ratio must be in (0, 1], got {self.overlap_ratio}")
        if self.energy_margin_db < 0.0:
            raise ValueError(f"energy_margin_db must be >= 0, got {self.energy_margin_db}")
        if not 0.0 < self.harmonic_ratio < 1.0:
            raise ValueError(f"harmonic_ratio must be in (0, 1), got {self.harmonic_ratio}")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError(f"min_confidence must be in [0, 1], got {self.min_confidence}")


@dataclass(slots=True)
class Settings:
    """Full configuration of one pipeline run."""

    models: ModelSettings = field(default_factory=ModelSettings)
    velocity: VelocitySettings = field(default_factory=VelocitySettings)
    conflicts: ConflictSettings = field(default_factory=ConflictSettings)

    #: root folder for results; each song gets ``<out>/<song-slug>/``.
    out_dir: Path = field(default_factory=lambda: Path("out"))
    #: override for the cache root; ``None`` means ``<out>/.cache``.
    cache_dir: Path | None = None

    device: str = "auto"
    jobs: int = 1
    sample_rate: int = DEFAULT_SAMPLE_RATE
    #: demucs chunk length in seconds; ``None`` keeps the model default and a
    #: smaller value is the fix for an out-of-memory run.
    segment: int | None = None

    #: split the drum stem into kick/snare/toms/hihat/cymbals (M3).
    split_drums: bool = True
    #: ignore cached stage results and recompute everything.
    force: bool = False
    #: keep intermediate wav files after export.
    keep_intermediate: bool = True

    def validate(self) -> None:
        """Raise :class:`ValueError` when the configuration cannot work."""
        if self.device not in DEVICES:
            expected = ", ".join(DEVICES)
            raise ValueError(f"unknown device {self.device!r}; expected one of {expected}")
        if self.jobs < 1:
            raise ValueError(f"jobs must be >= 1, got {self.jobs}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.segment is not None and self.segment <= 0:
            raise ValueError(f"segment must be positive or None, got {self.segment}")

    # --- paths -----------------------------------------------------------------

    def song_dir(self, song: Path) -> Path:
        """Output folder for one song."""
        return self.out_dir / slugify(Path(song).stem)

    def stems_dir(self, song: Path) -> Path:
        """Where separated wav files are written."""
        return self.song_dir(song) / "stems"

    def midi_dir(self, song: Path) -> Path:
        """Where MIDI files are written."""
        return self.song_dir(song) / "midi"

    def meta_path(self, song: Path) -> Path:
        """Sidecar JSON with tempo, grid, key and per-note confidence."""
        return self.song_dir(song) / "meta.json"

    def cache_root(self) -> Path:
        """Cache root, keyed by input file hash inside each stage."""
        return self.cache_dir if self.cache_dir is not None else self.out_dir / ".cache"

    def song_cache_dir(self, song: Path) -> Path:
        """Cache folder for one song."""
        return self.cache_root() / slugify(Path(song).stem)

    # --- construction ----------------------------------------------------------

    def with_overrides(self, **changes: Any) -> Settings:
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)

    @classmethod
    def from_cli(cls, *, out: Path | None = None, device: str = "auto", jobs: int = 1,
                 force: bool = False, model: str | None = None,
                 segment: int | None = None) -> Settings:
        """Build settings from already-parsed command line options."""
        settings = cls()
        if out is not None:
            settings.out_dir = Path(out).expanduser()
        settings.device = device
        settings.jobs = jobs
        settings.force = force
        settings.segment = segment
        if model is not None:
            settings.models = replace(settings.models, separator=model)
        return settings
