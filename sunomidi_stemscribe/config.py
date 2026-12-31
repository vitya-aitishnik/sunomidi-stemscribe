"""Settings for the whole pipeline: model names, thresholds and paths.

Everything tunable lives in one dataclass tree so that the CLI, the GUI and
the tests configure the pipeline the same way.  No third-party imports here:
this module must load on a bare interpreter.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

from .errors import UsageError

APP_NAME: Final[str] = "sunomidi-stemscribe"
APP_VERSION: Final[str] = "0.1.7"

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

#: Tempo used when the analysis produced nothing (a missing grid must not stop export).
DEFAULT_BPM: Final[float] = 120.0

#: Quantisation modes of the notation cleanup (``--quantize``); ``off`` keeps the
#: transcribed timing.
QUANTIZE_MODES: Final[tuple[str, ...]] = ("off", "1/16", "1/8")

#: Modes of the drum quantisation (``--quantize-percussion``).  ``kick_snare``
#: (default) snaps only the GM kick and snare notes — they mark the beat — and
#: leaves hats and cymbals where the drummer played them, because their timing is
#: the groove; ``all`` snaps the whole kit like any melodic stem; ``off`` never
#: moves a percussion attack.
QUANTIZE_PERCUSSION_MODES: Final[tuple[str, ...]] = ("kick_snare", "all", "off")

#: Modes of the key filter (``--key-filter``): ``off`` keeps every note, ``safe``
#: drops only short quiet notes outside the scale, ``strict`` drops all of them.
KEY_FILTER_MODES: Final[tuple[str, ...]] = ("off", "safe", "strict", "smart")

#: Modes of the short-note sweep (``--drop-short``): the last stage of the notation
#: cleanup, and the only one that deletes a note for being short *after* every other
#: rule had its chance to save it.  ``safe`` (default) drops a melodic note shorter
#: than half a unit — a click, not a note; ``strict`` drops anything shorter than the
#: whole unit; ``off`` keeps the text as the earlier stages left it.  Percussion is
#: never touched: a drum hit is short by nature, its length is not a note.
DROP_SHORT_MODES: Final[tuple[str, ...]] = ("off", "safe", "strict")

#: Profiles of ``--play-speed`` — who the hands belong to, as a multiplier ``k`` of
#: every tempo-dependent window of the notation cleanup.  ``slow`` is the player who
#: needs more room (k = 1.25: a longer minimum note, a longer legato tail, a wider
#: merge), ``normal`` is the reference (k = 1.0), ``fast`` is the player whose hands
#: move quicker than the sixteenth (k = 0.8).  The physical constants of the stage —
#: the 125 ms motor ceiling and ``min_gap`` — are *not* scaled by ``k``: a hand is a
#: hand whatever the tempo and the profile.
PLAY_SPEED_PROFILES: Final[dict[str, float]] = {"slow": 1.25, "normal": 1.0, "fast": 0.8}

#: Widest multiplier a raw ``--play-speed`` number may carry: outside it the profile
#: is not a fine tuning any more but a different stage (a 0.2 k would delete the
#: notation, a 5.0 k would glue the whole song into one chord).
PLAY_SPEED_K_MIN: Final[float] = 0.5
PLAY_SPEED_K_MAX: Final[float] = 2.5

#: Named values of ``--split-duration``.  ``off`` never divides a stem; ``auto``
#: takes the threshold from the tempo (see :data:`SPLIT_DURATION_AUTO_FACTOR`), and
#: any other value is an explicit threshold in milliseconds (``250``).
SPLIT_DURATION_MODES: Final[tuple[str, ...]] = ("off", "auto")

#: ``auto`` threshold as a share of the unit (a sixteenth): one and a half units.
#: At 96.77 BPM a unit is 155 ms, so the line lands at 232 ms — half a beat — and
#: a chord of whole notes goes to the accompaniment while a sixteenth-note line
#: stays in the melody.
SPLIT_DURATION_AUTO_FACTOR: Final[float] = 1.5

#: The two ends ``auto`` is clamped to.  Below 120 ms the rule would divide on the
#: debris of a fast song, and above 600 ms a slow ballad would put its whole
#: accompaniment in one track: the owner cannot check such a split by ear.
SPLIT_DURATION_MIN_S: Final[float] = 0.120
SPLIT_DURATION_MAX_S: Final[float] = 0.600

#: Named values of ``--split-basis``.  ``off`` never divides a stem; ``weights``
#: scores every note of a dense melodic stem (see :class:`SplitWeights`) and cuts
#: the score into 1–3 groups by a deterministic 1D k-means; ``median`` divides a
#: stem into **exactly two** tracks at its own median note length —
#: ``<stem>.long`` and ``<stem>.short`` — with no model and no k at all.  The older
#: ``--split-duration`` keeps working unchanged for compatibility; the bases are
#: mutually exclusive because they answer the same question differently.
SPLIT_BASIS_MODES: Final[tuple[str, ...]] = ("off", "weights", "median")

#: Values of ``--stem-policies``.  ``on`` (the default) lets
#: :data:`DEFAULT_STEM_POLICIES` decide four knobs of the cleanup per stem — the
#: profile of the hands, the key filter, the short-note sweep and the split base;
#: ``off`` runs every stem with the one global :class:`HumanizeSettings`, which is
#: what the stage did before the table existed.
STEM_POLICY_MODES: Final[tuple[str, ...]] = ("on", "off")

#: Named values of ``--preset`` — a shorthand for a *combination* of the cleanup
#: flags, so the owner does not have to build it out of three options every time.
#:
#: ``full`` is the pipeline as it was before the preset existed: the per-stem table
#: divides a dense melodic stem by the weighted model, so ``other`` comes out as
#: ``other.chords``/``other.lead``/``other.pad``.
#:
#: ``simple`` is the four-track mode the owner chose by ear: *no* stem is divided
#: (``--split-basis off`` for every stem, pinned against the table), while the
#: per-stem policies of the clean-up stay on — ``other`` stays one track and keeps
#: its strict profile, ``guitar`` its soft one, ``bass`` its mid-strict one and the
#: kit keeps no policy at all.  Nothing else changes: ``play_speed``, ``drop_short``,
#: ``key_filter`` and the quantization stay exactly as the flags and the table say.
#:
#: ``two`` is the six-track mode of the owner's second and third listening:
#: ``other`` is divided into **exactly two** tracks by its own median note length
#: (``other.long``/``other.short``, no k-means, both with the strictest filter of the
#: table), ``guitar`` is played two steps stricter than the soft default
#: (1.5/``strict``/``strict``) **and** divided into its two sources by the vertical
#: (``guitar.rhythm``/``guitar.lead``, :class:`GuitarSplitSettings`), ``bass`` and
#: ``drums`` keep the policies they had.  Six tracks: ``bass``, ``other.long``,
#: ``other.short``, ``guitar.rhythm``, ``guitar.lead``, ``drums`` — five when the
#: guitar turned out to be one player after all and its row left it whole.
PRESET_MODES: Final[tuple[str, ...]] = ("full", "simple", "two")

#: The preset a run gets when the owner did not name one.
DEFAULT_PRESET: Final[str] = "full"

#: One line per preset, written into the sidecars next to the chosen name, so a
#: folder left on disk explains itself without the README.
PRESET_DESCRIPTIONS: Final[dict[str, str]] = {
    "full": "other делится по весам на chords/lead/pad; политики на стем включены",
    "simple": "other одной дорожкой: деление выключено у всех стемов; "
              "политики на стем включены (four-track)",
    "two": "other ровно двумя дорожками по медианной длине (long/short), обе — "
           "самый строгий фильтр; guitar строже и двумя источниками по вертикали "
           "(rhythm/lead); bass и drums как прежде (six-track)",
}

#: The four knobs a stem policy may set.  Every other field of
#: :class:`HumanizeSettings` stays global: a policy describes an *instrument*, and
#: an instrument changes how much room the hands need, how strictly a wrong note is
#: cut and how a dense part is divided — not the motor ceiling of a hand.
#:
#: :attr:`StemPolicy.pitch_range` is deliberately absent: it is not a setting of the
#: stage (nothing in :class:`HumanizeSettings` mirrors it) but physics of the
#: instrument, applied by the stage itself to every stem of the table.
STEM_POLICY_FIELDS: Final[tuple[str, ...]] = (
    "play_speed",
    "drop_short",
    "key_filter",
    "split_basis",
    "merge_same_pitch",
    "vibrato_filter",
)

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


def _clamp(value: float, low: float, high: float) -> float:
    """``value`` squeezed into ``low..high``; used by the tempo-dependent thresholds."""
    return max(low, min(high, float(value)))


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
    #: drum separator that yields kick/snare/toms/hihat/cymbals. ``none`` is
    #: the shipped answer: LarsNet is NC-only without a code licence and drumsep
    #: has no hi-hat, so M3 classifies the whole drums stem instead
    #: (``sunomidi_stemscribe.drums``, docs/model-notes.md §6).
    drum_separator: str = "none"
    #: monophonic transcriber for bass, vocals and lead lines.
    mono_transcriber: str = "basic-pitch"
    #: polyphonic / multi-instrument transcriber for piano and guitars.
    #: ``basic-pitch`` (ONNX, Apache-2.0) since M4: YourMT3+ is GPL-3.0 on the
    #: code and MuScriptor is CC BY-NC on the weights (docs/model-notes.md §4,
    #: §8), so neither can ship. ``transkun-v2`` stays the optional solo-piano
    #: specialist and is not wired into the pipeline yet.
    poly_transcriber: str = "basic-pitch"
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
    #: exponent of the percentile-to-velocity curve: positions are raised to
    #: this power before they are scaled onto the MIDI range.  ``1.0`` is the
    #: plain linear map M3/M4 already use; below ``1.0`` lifts quiet notes
    #: (MIDI velocity is closer to perceived loudness than to amplitude), above
    #: ``1.0`` pushes them down.  Kept at 1.0 so the M3/M4 numbers stay
    #: reproducible until a listening test justifies a different curve.
    gamma: float = 1.0

    #: width of the measurement band around the note, in semitones each way.
    #: Two semitones capture the fundamental with its spectral skirt while
    #: staying clear of the second harmonic (12 semitones up) and of the
    #: sub-octave (12 down), which is what makes the value a measure of *this*
    #: note and not of its neighbours.
    band_semitones: float = 2.0
    #: audio window measured after the attack, in seconds.
    attack_window_s: float = 0.05
    #: FFT size: 8192 samples at 44.1 kHz = 5.4 Hz bins, enough to resolve the
    #: two bins a low bass note occupies (E1 = 41 Hz, band 36..46 Hz).
    n_fft: int = 8192
    #: silence guard; energy is clamped up to this value so log() never sees 0.
    energy_floor_db: float = -90.0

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
        if not 0.1 <= self.gamma <= 4.0:
            raise ValueError(f"gamma must be in 0.1..4.0, got {self.gamma}")
        if self.band_semitones <= 0.0:
            raise ValueError(f"band_semitones must be positive, got {self.band_semitones}")
        if self.attack_window_s <= 0.0:
            raise ValueError(f"attack_window_s must be positive, got {self.attack_window_s}")
        if self.n_fft < 256:
            raise ValueError(f"n_fft must be >= 256, got {self.n_fft}")
        if self.energy_floor_db > 0.0:
            raise ValueError(f"energy_floor_db must be <= 0, got {self.energy_floor_db}")


@dataclass(slots=True, frozen=True)
class ConflictSettings:
    """Thresholds for cross-stem conflict resolution and harmonic filtering."""

    #: two notes at the same pitch overlapping more than this are duplicates.
    overlap_ratio: float = 0.70
    #: winner keeps the note when its band energy leads by at least this much.
    energy_margin_db: float = 3.0
    #: a note with a same-onset sub-harmonic above this ratio is a ghost.
    harmonic_ratio: float = 0.60
    #: a note whose band energy is this many dB below the stem's own p95 is not
    #: in the audio at all: basic-pitch keeps reporting notes through near-silent
    #: passages (measured: 40 % of the test bass stem is below -70 dB RMS and a
    #: quarter of its notes were invented there).  Relative to the stem, not
    #: absolute, so a quiet song is not emptied.
    stem_floor_margin_db: float = 40.0
    #: ...and the sub-harmonic must also lead by this many dB.  A second
    #: harmonic of a played note sits 10-20 dB below its fundamental, while the
    #: two notes of a played octave are within a few dB of each other, so the
    #: margin is what keeps real octaves in the track and drops the ghosts.
    harmonic_db_margin: float = 6.0
    #: two attacks closer than this belong to the same onset.
    same_onset_s: float = 0.05
    #: confidence of a note whose duplicate could not be decided by energy.
    ambiguous_confidence: float = 0.40
    #: notes below this confidence are exported but flagged as doubtful.
    min_confidence: float = 0.30

    def __post_init__(self) -> None:
        if not 0.0 < self.overlap_ratio <= 1.0:
            raise ValueError(f"overlap_ratio must be in (0, 1], got {self.overlap_ratio}")
        if self.energy_margin_db < 0.0:
            raise ValueError(f"energy_margin_db must be >= 0, got {self.energy_margin_db}")
        if not 0.0 < self.harmonic_ratio < 1.0:
            raise ValueError(f"harmonic_ratio must be in (0, 1), got {self.harmonic_ratio}")
        if self.harmonic_db_margin < 0.0:
            raise ValueError(f"harmonic_db_margin must be >= 0, got {self.harmonic_db_margin}")
        if self.stem_floor_margin_db < 0.0:
            raise ValueError(f"stem_floor_margin_db must be >= 0, got {self.stem_floor_margin_db}")
        if self.same_onset_s < 0.0:
            raise ValueError(f"same_onset_s must be >= 0, got {self.same_onset_s}")
        if not 0.0 < self.ambiguous_confidence <= 1.0:
            raise ValueError(
                f"ambiguous_confidence must be in (0, 1], got {self.ambiguous_confidence}"
            )
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError(f"min_confidence must be in [0, 1], got {self.min_confidence}")


#: Какие движки барабанов существуют: правила, обученная модель, выбор по наличию.
DRUM_ENGINES: tuple[str, ...] = ("auto", "classic", "adtof")


@dataclass(slots=True, frozen=True)
class DrumSettings:
    """Tunables of the M3 drum classifier (see :mod:`sunomidi_stemscribe.drums`).

    The drum stem is not split by a model, so the numbers below are the whole
    "model": four analysis bands, the score references that turn their energy
    shares into kick/snare/hi-hat votes, and the onset detector's sensitivity.
    Defaults were measured on the test recording in ``testdata/`` and verified
    against the beat grid (kicks land on beat 1, snares on 2 and 4, hats on the
    off-beats).
    """

    #: analysis band edges in Hz: sub-bass of the kick, body of the snare and
    #: toms, the middle where cymbals start, and the air band of the hi-hat.
    kick_band: tuple[float, float] = (30.0, 150.0)
    body_band: tuple[float, float] = (150.0, 1500.0)
    mid_band: tuple[float, float] = (1500.0, 6000.0)
    high_band: tuple[float, float] = (6000.0, 16000.0)

    #: STFT resolution; a 5.8 ms hop keeps the onset time within one frame.
    n_fft: int = 2048
    hop_length: int = 256
    #: window summed around an onset to describe the attack.
    attack_window_s: float = 0.05
    #: window used for the attack peak that becomes velocity.
    peak_window_s: float = 0.06
    #: window used for the hat decay test when open hats are detected.
    tail_window_s: float = 0.35

    #: ``librosa.onset.onset_detect`` sensitivity: higher delta, fewer onsets.
    onset_delta: float = 0.10
    #: frames to skip after an onset (``wait`` = hop_length // frames).
    onset_wait: int = 4
    #: hits closer than this are one hit; the louder one is kept.
    min_gap_s: float = 0.04

    #: score references: energy share that counts as a full vote.
    kick_share_ref: float = 0.12
    #: a kick's spectrum stays below this centroid.
    kick_centroid_hz: float = 600.0
    #: flatness of the snare body band that counts as "noisy enough".
    snare_flatness_ref: float = 0.25
    snare_centroid_hz: float = 1000.0
    snare_centroid_spread: float = 900.0
    snare_body_ref: float = 0.60
    #: a hi-hat's centroid starts here and spans ``hat_centroid_span``.
    hat_centroid_min_hz: float = 1600.0
    hat_centroid_span: float = 1400.0
    hat_flatness_ref: float = 0.60
    high_share_ref: float = 0.03

    #: classify long hi-hats as open (GM 46) instead of closed (GM 42).
    #: Off by default: on a leaked drum stem the high band is smeared by bleed
    #: and the decay test is unreliable (measured on the test recording).
    detect_open_hats: bool = False
    #: a hat decays to ``decay_ratio`` of its peak in less than this -> closed.
    open_hat_min_decay_s: float = 0.18
    decay_ratio: float = 0.25

    #: hits quieter than this share of the stem's p95 peak are bleed, not hits.
    min_peak_ratio: float = 0.01

    #: Каким движком транскрибировать барабаны: ``auto`` — ADTOF, если он
    #: установлен, иначе классификатор; ``adtof`` — только модель (неустановленная
    #: модель тогда ошибка, а не тихий откат); ``classic`` — только правила.
    engine: str = "auto"
    #: Пороги пик-пика ADTOF, по одному на класс (бочка, снейр, хэт, том, тарелка).
    adtof_thresholds: str = "0.22,0.24,0.32,0.22,0.30"
    #: ``cpu`` или ``cuda``; CPU хватает: одна CRNN на трёхминутный стем — секунды.
    adtof_device: str = "cpu"
    #: Частота кадров активаций модели; менять только вместе с весами.
    adtof_fps: int = 100
    #: Сдвиг всех событий модели, секунды. Измерено на размеченном такте: ADTOF
    #: ставит удары на ~20 мс раньше, чем они слышны, сдвиг постоянный.
    adtof_shift_s: float = 0.020
    #: Длина ноты-удара в MIDI; сам удар — точка, длительность нужна только
    #: для редактора.
    adtof_note_s: float = 0.1

    def __post_init__(self) -> None:
        bands = (self.kick_band, self.body_band, self.mid_band, self.high_band)
        for name, (low, high) in zip(("kick", "body", "mid", "high"), bands):
            if not 0.0 < low < high:
                raise ValueError(f"{name} band must satisfy 0 < low < high, got {low}..{high}")
        if not 0.0 <= self.min_peak_ratio < 1.0:
            raise ValueError(f"min_peak_ratio must be in [0, 1), got {self.min_peak_ratio}")
        if self.engine not in DRUM_ENGINES:
            expected = ", ".join(DRUM_ENGINES)
            raise ValueError(f"drum engine must be one of {expected}, got {self.engine!r}")
        if self.adtof_device not in ("cpu", "cuda"):
            raise ValueError(f"adtof_device must be 'cpu' or 'cuda', got {self.adtof_device!r}")
        if self.adtof_note_s <= 0.0:
            raise ValueError(f"adtof_note_s must be positive, got {self.adtof_note_s}")
        if self.hop_length < 1 or self.n_fft < self.hop_length:
            raise ValueError(
                f"need n_fft >= hop_length >= 1, got {self.n_fft} and {self.hop_length}"
            )
        if not 0.0 < self.decay_ratio < 1.0:
            raise ValueError(f"decay_ratio must be in (0, 1), got {self.decay_ratio}")


@dataclass(slots=True, frozen=True)
class GuitarSplitSettings:
    """Tunables of the vertical split of a guitar stem into rhythm and lead.

    The owner's third listening of ``track2``: the ``guitar`` stem of the 6-source
    model holds **two players** — a rhythm guitar (chords, strums, mutes: its notes
    stand in a *stack*) and a lead guitar (single notes, melismas).  Length cannot
    tell them apart — a strummed chord is short, a held solo note is long, and both
    happen in either part — so the line is drawn **vertically**: a note that sounds
    together with another note of the same stem is a chord tone, a note that sounds
    alone is a melody note.

    "Sounds together" is two conditions, and both must hold (the owner's fourth
    listening corrected an attack-window rule into this one):

    * **overlap** — the sounding intervals of the two notes intersect at all.  A
      strummed or arpeggiated chord starts its notes one after another and holds them
      together; that is a chord, not a melody, and an attack-window rule misses it;
    * **comparable length** — the two durations agree within ``duration_tolerance``
      (±35 % of the shorter note).  This is what keeps a long melody note over short
      chord stabs out of the accompaniment: it overlaps them in time, but it is not
      one of their voices.

    ``simultaneity_s`` (±30 ms) is now only the *strength* of a link: two notes that
    also start together are one hand striking one chord, and the sidecar reports how
    often that happens.  It no longer decides anything.

    ``smooth_s`` and ``rhythmic_share`` keep the rule from firing on a single note:
    the decision is not taken per note but per **window** of ±0.75 s.  The share is
    measured by *simultaneity at the attacks* — how many notes of the window are
    covered by another sounding note at their own start (``StackMoment.voices``) —
    and not by the number of attacks inside the window: with overlapping notes almost
    every attack is in some stack, so counting stacks would make the window vote
    always yes.  When ``rhythmic_share`` (70 %) of the window sounds together, the
    whole window is rhythm; otherwise a lone note between two chords — a passing tone
    of the accompaniment, a muted scratch — would be torn out into the solo track.

    ``top_voice_factor`` is the one exception decided per note: the highest note of
    its stack that also lasts longer than ``top_voice_factor`` × the median note of
    the stem is a melody played over the accompaniment, and it goes to the lead
    track even inside a chord.  1.5 is deliberately high: the notes of a strummed
    chord are within a few percent of each other and the top one is not a melody just
    for being on top.
    """

    #: half-width of the "these two attacks are one strike" window, seconds.  Secondary
    #: evidence of a chord (the sidecar reports it); the stack itself is decided by
    #: overlap and comparable length, not by this window.
    simultaneity_s: float = 0.030
    #: two notes of one stack agree in length within this share of the shorter one.
    duration_tolerance: float = 0.35
    #: half-width of the smoothing window, seconds.
    smooth_s: float = 0.750
    #: share of simultaneously sounding attacks that sends a whole window to rhythm.
    rhythmic_share: float = 0.70
    #: a top voice longer than this multiple of the stem's median note is a melody.
    top_voice_factor: float = 1.50

    def __post_init__(self) -> None:
        if self.simultaneity_s <= 0.0:
            raise ValueError(f"simultaneity_s must be positive, got {self.simultaneity_s}")
        if not 0.0 < self.duration_tolerance < 1.0:
            raise ValueError(
                f"duration_tolerance must be in (0, 1), got {self.duration_tolerance}"
            )
        if self.smooth_s < 0.0:
            raise ValueError(f"smooth_s must be >= 0, got {self.smooth_s}")
        if not 0.5 <= self.rhythmic_share <= 1.0:
            raise ValueError(
                f"rhythmic_share must be in 0.5..1.0, got {self.rhythmic_share}"
            )
        if self.top_voice_factor <= 0.0:
            raise ValueError(
                f"top_voice_factor must be positive, got {self.top_voice_factor}"
            )


@dataclass(slots=True, frozen=True)
class MelodicSettings:
    """Tunables of the M4 melodic transcription (see :mod:`sunomidi_stemscribe.melodic`).

    basic-pitch itself is an 88-key piano model: it happily reports two or three
    pitches at once on a bass or vocal stem, because the second harmonic of the
    note and a leaking guitar look exactly like extra voices.  The numbers below
    are the rules that turn its output back into something playable.
    """

    #: notes shorter than this are model debris, not playing (< 50 ms).
    min_note_s: float = 0.05
    #: two note starts closer than this are one attack, not two notes.
    same_onset_s: float = 0.03
    #: onset/frame thresholds handed to basic-pitch; defaults from its README.
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3

    #: bass register: E1..C4.  A bass stem above C4 is a harmonic of the same
    #: note or a leaking guitar, not a bass line — those notes stay in the track
    #: but carry the ``above_register`` flag, so M5 can decide about them.
    bass_low_pitch: int = 24
    bass_high_pitch: int = 60
    #: everything below the register is flagged the same way.
    flag_out_of_register: bool = True

    def __post_init__(self) -> None:
        if self.min_note_s <= 0.0:
            raise ValueError(f"min_note_s must be positive, got {self.min_note_s}")
        if self.same_onset_s < 0.0:
            raise ValueError(f"same_onset_s must be >= 0, got {self.same_onset_s}")
        if not 0.0 <= self.onset_threshold <= 1.0:
            raise ValueError(f"onset_threshold must be in [0, 1], got {self.onset_threshold}")
        if not 0.0 <= self.frame_threshold <= 1.0:
            raise ValueError(f"frame_threshold must be in [0, 1], got {self.frame_threshold}")
        if self.same_onset_s >= self.min_note_s:
            raise ValueError(
                "same_onset_s must be smaller than min_note_s, otherwise a note "
                f"can be merged away entirely ({self.same_onset_s} >= {self.min_note_s})"
            )
        if not 0 <= self.bass_low_pitch < self.bass_high_pitch <= 127:
            raise ValueError(
                "bass register must satisfy 0 <= low < high <= 127, got "
                f"{self.bass_low_pitch}..{self.bass_high_pitch}"
            )

    def register_of(self, stem: str) -> tuple[int, int] | None:
        """Pitch range a stem is allowed to play, or ``None`` if unbounded."""
        return (self.bass_low_pitch, self.bass_high_pitch) if stem == "bass" else None


@dataclass(slots=True, frozen=True)
class StemGateSettings:
    """Auto-skip of stems that hold no content at all (any stem, M4).

    demucs returns every source it was asked for even when the mix has no such
    instrument.  On ``testdata/track2.mp3`` the 6-source model returned a
    ``piano`` source at -56 dB RMS with a 0.065 peak — a breath of bleed, no
    notes — and transcribing it costs a whole basic-pitch pass for a track that
    ends up empty.  A stem is empty when **either** number is below its floor:
    one loud click has a peak above the floor but an RMS below it, and a steady
    hiss never reaches the peak floor at all.  Both checks are absolute, so the
    answer does not depend on how loud the rest of the song is.  The thresholds
    live here, in the settings tree, so a run can be repeated with different
    ones without touching the code.
    """

    #: RMS of the whole file in dBFS; below this the stem carries no music.
    min_rms_db: float = -45.0
    #: absolute peak of the whole file, ``0..1``; below this nothing was played.
    min_peak: float = 0.02

    def __post_init__(self) -> None:
        if not self.min_rms_db <= 0.0:
            raise ValueError(f"min_rms_db must be <= 0 dBFS, got {self.min_rms_db}")
        if not 0.0 < self.min_peak <= 1.0:
            raise ValueError(f"min_peak must be in (0, 1], got {self.min_peak}")


def play_speed_multiplier(value: str | float) -> float:
    """Multiplier ``k`` of one ``--play-speed`` value: a profile name or a number.

    ``slow`` is 1.25, ``normal`` 1.0 and ``fast`` 0.8 (see
    :data:`PLAY_SPEED_PROFILES`); a raw number such as ``1.15`` is accepted for fine
    tuning and must be finite and inside ``PLAY_SPEED_K_MIN..PLAY_SPEED_K_MAX``.
    Everything else raises :class:`ValueError` naming the accepted values: a typo
    must fail loudly instead of quietly changing the note text.
    """
    if isinstance(value, bool):
        raise ValueError(f"play_speed must be a profile name or a number, got {value!r}")
    if isinstance(value, (int, float)):
        k = float(value)
    else:
        text = str(value).strip().lower().replace(",", ".")
        if text in PLAY_SPEED_PROFILES:
            return PLAY_SPEED_PROFILES[text]
        try:
            k = float(text)
        except (TypeError, ValueError):
            accepted = ", ".join(PLAY_SPEED_PROFILES)
            raise ValueError(
                f"play_speed must be one of {accepted} or a number, got {value!r}"
            ) from None
    if not math.isfinite(k) or not PLAY_SPEED_K_MIN <= k <= PLAY_SPEED_K_MAX:
        raise ValueError(
            "play_speed multiplier must be finite and in "
            f"[{PLAY_SPEED_K_MIN}, {PLAY_SPEED_K_MAX}], got {value!r}"
        )
    return k


def play_speed_profile(value: str | float) -> str:
    """Name of the profile ``value`` stands for — ``slow``/``normal``/``fast`` or ``custom``.

    A raw number that happens to equal a profile multiplier is reported as that
    profile (``--play-speed 1.0`` *is* ``normal``); any other number is ``custom``,
    so the sidecar never claims a named profile the owner did not choose.
    """
    k = play_speed_multiplier(value)
    for name, known in PLAY_SPEED_PROFILES.items():
        if abs(k - known) < 1e-9:
            return name
    return "custom"


def split_duration_ms(value: str | float) -> float | None:
    """Explicit threshold of one ``--split-duration`` value, in milliseconds.

    ``off`` and ``auto`` name no fixed number and return ``None``; anything else
    must be a positive, finite number of milliseconds.  A typo fails here, naming
    the accepted values: a silently wrong threshold would divide the stem along
    the wrong length, and that is heard as notes jumping between two tracks.
    """
    if isinstance(value, bool):
        raise ValueError(
            f"split_duration must be off, auto or a number of milliseconds, got {value!r}"
        )
    if isinstance(value, (int, float)):
        milliseconds = float(value)
    else:
        text = str(value).strip().lower().replace(",", ".")
        if text in SPLIT_DURATION_MODES:
            return None
        try:
            milliseconds = float(text)
        except (TypeError, ValueError):
            accepted = ", ".join(SPLIT_DURATION_MODES)
            raise ValueError(
                f"split_duration must be one of {accepted} or a number of "
                f"milliseconds, got {value!r}"
            ) from None
    if not math.isfinite(milliseconds) or milliseconds <= 0.0:
        raise ValueError(
            f"split_duration threshold must be a positive number of milliseconds, got {value!r}"
        )
    return milliseconds


@dataclass(slots=True, frozen=True)
class SplitWeights:
    """Weights of the seven features of the ``--split-basis weights`` model.

    Each feature is measured on the notes **as transcribed** — before MERGE,
    LEGATO, MIN_DUR or QUANTIZE touch them (see
    :class:`~sunomidi_stemscribe.humanize.RawFeatureIndex`) — normalised to ``0..1`` inside
    its own stem, then **multiplied by its weight** and the weighted vector is
    clustered by k-means: the weight is the scale of the axis, not a coefficient of
    a single score.  So raising ``duration`` pulls the clusters apart along the
    length axis, and raising ``polyphony`` pulls them apart along the overlap axis
    — the owner can tilt the model without changing the decision rule.  The weights
    must sum to exactly 1.

    **Top voice** is the melody axis: the highest note of a sounding stack is almost
    always the melody or the counter-melody, the notes under it are the
    accompaniment.  It is the only feature that separates a lead line from an inner
    voice of the same length and loudness, which is why it carries the second
    largest scale (0.25).

    **Polyphony by overlap** carries the chord/line distinction: a note that sounds
    together with three others is a chord, a pad or an underlay whatever the attacks
    say.  The owner's correction: simultaneity of *attacks* is the wrong test for a
    piano — a rolled chord, a guitar arpeggio and a drum roll spread their attacks
    over 30–150 ms and are still one chord.  Overlap sees through that and does not
    depend on the tempo.  Both overlap features are read on the raw note lengths: a
    legato tail or a ``play-speed`` stretch says how long the note is *heard*, not
    how many fingers held it, and a padded tail can make a single line look like a
    thirteen-voice chord.

    **Duration** is the largest single scale (0.30), because a pad physically cannot
    play fast.  **Attack harmony** is a small auxiliary axis: two attacks within
    half a unit whose pitches form a chord interval.  **Metrical position** tells a
    downbeat pad from a syncopated line, and velocity/register separate a melody
    from an inner line that shares its lengths.
    """

    #: ``(duration - p10) / (p90 - p10)``: long notes score high (the pad/body).
    duration: float = 0.30
    #: 1 when this note is the highest of every note it sounds together with, 0 when
    #: another voice sits above it.  Always 0 for the bass, which has no melody under it.
    top_voice: float = 0.25
    #: number of *other* notes overlapping this one by at least 20 ms: 1 voice -> 0,
    #: 4 voices (3 others) -> 1; a 5+ voice stack stays at 1.
    polyphony: float = 0.15
    #: 1 when another attack within half a unit forms a chord interval with this note.
    attack_harmony: float = 0.05
    #: ``(velocity - median) / IQR``, normalised by the stem's percentiles.
    velocity: float = 0.10
    #: pitch relative to the stem's median, normalised by the stem's percentiles.
    register: float = 0.10
    #: closeness to the nearest beat: 1 on the beat, 0 halfway between two beats.
    metrical_position: float = 0.05

    def __post_init__(self) -> None:
        names = (
            "duration",
            "top_voice",
            "polyphony",
            "attack_harmony",
            "velocity",
            "register",
            "metrical_position",
        )
        for name in names:
            weight = getattr(self, name)
            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError(
                    f"split weight {name} must be in [0, 1], got {weight!r}"
                )
        total = sum(getattr(self, name) for name in names)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "split weights must sum to 1.0, got "
                f"{total:.6f} ("
                + ", ".join(f"{name} {getattr(self, name)}" for name in names)
                + ")"
            )

    def as_dict(self) -> dict[str, float]:
        """The weights as written into the ``split`` block of ``humanize.json``."""
        return {
            "duration": self.duration,
            "top_voice": self.top_voice,
            "polyphony": self.polyphony,
            "attack_harmony": self.attack_harmony,
            "velocity": self.velocity,
            "register": self.register,
            "metrical_position": self.metrical_position,
        }


@dataclass(slots=True, frozen=True)
class HumanizeSettings:
    """Tunables of the notation cleanup before export (see :mod:`sunomidi_stemscribe.humanize`).

    The profile is **an amateur who can play** — a competent listener with an
    instrument, not a session player and not the model's own report.  Two
    priorities decide every number here: a note starts where the count says it
    starts, and it is not torn in the middle.  Long notes are also much easier to
    trim in a DAW than a row of fragments to glue back together.

    **One unit is a sixteenth of a beat** (``beat / 4``): 170 ms at 88.24 BPM.  Every
    window of the stage is a share of that unit, clamped so that a very fast and a
    very slow song both get playable numbers (at 60 BPM a sixteenth is 250 ms and
    merging 125 ms of silence would swallow real repeated notes):

    * ``merge_window = clamp(0.5 unit, 60, 140)`` — silence under which two
      fragments of one pitch are one press (85 ms at 88 BPM);
    * ``min_gap      = clamp(0.25 unit, 45, 90)`` — the hard floor under which two
      attacks are one attack (45 ms at 88 BPM, a 1/32);
    * ``min_duration = clamp(unit, 100, 250)`` — a note shorter than the unit is
      model debris, not articulation (170 ms at 88 BPM);
    * ``legato tail  = 0.75 unit`` — how far a clipped tail is carried when nothing
      follows it in the stem (127 ms at 88 BPM).

    **The hand behind the number is a profile, not a step.**  ``play_speed``
    multiplies every one of those tempo-dependent windows by ``k``: ``fast`` (0.8)
    shrinks them, ``slow`` (1.25) grows them, and a raw number such as ``1.15``
    moves the profile between the two.  Nothing is switched on a step, so the
    difference between two neighbouring values of ``k`` is a few milliseconds and
    never a different rule.  The multiplier is applied *inside* the clamps, so a
    slow profile cannot push the minimum note past the playable 250 ms ceiling.

    Three rules do *not* scale with tempo, because they describe a body and not a
    bar:

    * **the motor ceiling** — a hand cannot repeat one key faster than eight times
      a second, so two attacks of one pitch closer than ``motor_floor_s`` (125 ms)
      are one press whatever their velocities.  The one exception is a tremolo: a
      series of three or more repeats spaced evenly (within
      ``tremolo_step_tolerance_s``) is a deliberate effect and is left alone;
    * **velocity** — one strike at one strength is one press (``merge_velocity_soft``),
      two strikes 28 or more apart were really played twice (``merge_velocity_hard``),
      and in between the gap decides;
    * **the chord** — notes starting together are decided as a body.
    """

    #: PLAY SPEED: profile of the player's hands.  ``slow``/``normal``/``fast`` or a
    #: raw multiplier; it scales ``merge_gap``, ``min_duration``, the legato trigger
    #: and the legato tail by ``k`` (1.25 / 1.0 / 0.8) and leaves the motor ceiling and
    #: ``min_gap`` alone, because those two are the body, not the tempo.
    play_speed: str | float = "normal"

    #: MERGE: share of a unit within which two fragments of one pitch are one press.
    merge_share: float = 0.5
    merge_min_s: float = 0.060
    merge_max_s: float = 0.140

    #: MERGE by velocity (the owner's rule, independent of tempo): two fragments
    #: whose velocities differ by at most this are the same press torn apart by the
    #: model, so they are joined even across ``merge_hard_gap_s`` of silence.
    merge_velocity_soft: int = 12
    #: ...and two attacks that differ by at least this much were really played
    #: twice: they stay two notes whatever the gap.
    merge_velocity_hard: int = 28
    #: Склеивать ли ноты одной высоты в MERGE. ``False`` выключает склейку у
    #: инструмента, который повторяет одну ноту как приём (бас): тогда остаются
    #: только «одна атака» из MIN_GAP и потолок моторики.
    merge_same_pitch: bool = True
    #: widest silence the soft-velocity rule may bridge.
    merge_hard_gap_s: float = 0.120
    #: notes starting within this window of each other are one chord, and a chord
    #: is merged or kept as a body, not pitch by pitch (owner's rule).
    chord_window_s: float = 0.015

    #: MOTOR: fastest repetition of one pitch a hand can strike — 8 attacks a
    #: second.  Anything closer is one press, whatever the velocity difference.
    motor_floor_s: float = 0.125
    #: ...unless the repeats are an evenly spaced series of this many notes, i.e. a
    #: tremolo, which is a technique and not a model artefact.
    tremolo_series: int = 3
    #: how equal the steps of a tremolo have to be (owner's ±10 ms).
    tremolo_step_tolerance_s: float = 0.010

    #: MIN_DUR: one unit — a note shorter than the subdivision the grid counts in
    #: cannot be played as written, it is debris.
    min_duration_share: float = 1.0
    min_duration_min_s: float = 0.100
    min_duration_max_s: float = 0.250

    #: MIN_GAP: two attacks of one pitch closer than this are one attack.  The
    #: plan calls it a 1/32 note; numerically it is a quarter of a unit.
    min_gap_share: float = 0.25
    min_gap_min_s: float = 0.045
    min_gap_max_s: float = 0.090

    #: LEGATO: a tail that nothing follows is carried to this share of a unit.
    legato_tail_share: float = 0.75
    #: LEGATO: a note is "clipped" — and therefore carried to the next attack of
    #: its stem — when less than this share of a unit of silence is left before
    #: that attack (and always when the note is shorter than the unit).
    legato_trigger_share: float = 0.5

    #: a too-short note is deleted instead of extended when its velocity is below
    #: this percentile of the song — a quiet blip is model debris, a loud one is a
    #: real grace note and gets lengthened.
    quiet_percentile: float = 20.0
    #: DENSITY: a stem that fires more often than this many attacks a second is a
    #: dense part (a run, a strummed chord, a pad under arpeggios), and there a quiet
    #: short note is only deleted when it is *buried* in a louder note next to it —
    #: see :attr:`dense_neighbour_window_s`.  8 attacks a second is the same order of
    #: magnitude as the motor ceiling: past it a single voice cannot speak alone.
    dense_attack_rate: float = 8.0
    #: DENSITY: the rate is measured around the note, in this half-width window, not
    #: over the whole stem — a stem is dense in the chorus and sparse in the intro,
    #: and a blip in the intro is not "buried in a chord" just because the part gets
    #: busy two bars later.
    dense_window_s: float = 0.5
    #: DENSITY: half-width of the neighbourhood searched for the louder note that
    #: buries a quiet one.  ±30 ms is one frame of a strum — long enough to catch a
    #: chord spread by a hand, short enough not to catch the next eighth.
    dense_neighbour_window_s: float = 0.030

    #: ALIGN: compensate the per-stem latency measured against the 1/16 grid.
    align: bool = True
    #: grid subdivisions per beat used for the offset measurement (4 = sixteenth).
    align_grid: int = 4
    #: a difference larger than this is not latency but a genuinely different
    #: placement (swing, rubato, a wrong bar) — warn and leave the stem alone.
    align_max_shift_s: float = 0.040

    #: QUANTIZE: ``off``, ``1/16`` or ``1/8``.  On by default: an amateur plays
    #: *around* the grid for feel, so the attacks are pulled to it while the move
    #: stays inside ``quantize_max_share`` of a step.
    quantize: str = "1/16"
    #: an attack is only snapped when the move stays inside this share of a step.
    quantize_max_share: float = 0.30
    #: QUANTIZE of the kit: ``kick_snare`` (default), ``all`` or ``off``.  A kick
    #: and a snare state the beat and belong on the grid; a hat or a cymbal plays
    #: *around* it — an eighth-note shuffle lives in the 10–30 ms a hat sits off the
    #: sixteenth — so snapping the whole kit flattens the groove the owner heard.
    quantize_percussion: str = "kick_snare"

    #: KEY FILTER: ``off`` (default), ``safe`` or ``strict``, against the key of
    #: ``meta.json``.  ``safe`` drops a note outside the scale only when it is both
    #: shorter than the unit and quieter than the median of its stem — the profile of
    #: an artefact, not of a blue note the player meant.  ``strict`` drops every note
    #: outside the scale, for a song that stays in one key.
    key_filter: str = "off"
    #: below this key confidence neither mode removes anything: a doubtful tonality
    #: must not delete notes, the sidecar says so instead.
    key_confidence_min: float = 0.60
    #: нота вне лада длиннее этого остаётся в файле с флагом ``out_of_key``:
    #: длинная чужая ступень — это педаль или блюзовая нота, а не мусор.
    key_filter_keep_long_s: float = 0.12
    #: Вибрато: во сколько раз длинная нота должна быть длиннее осколка в полутоне,
    #: чтобы осколок считался качанием (измерено на треке: 2.0 ловит 17 из 606).
    vibrato_ratio: float = 2.0
    #: и какую долю осколка должна перекрывать длинная нота.
    vibrato_overlap_share: float = 0.5
    #: выключать ли полутоновые осколки вибрато. По умолчанию **выключено**:
    #: отличить качание от хроматического проходящего тона без аудио нельзя,
    #: поэтому правило включается политикой конкретного инструмента (гитара).
    vibrato_filter: bool = False
    #: осколок вибрато не бывает длиннее этого: качание — короткая доля ноты.
    vibrato_max_short_s: float = 0.30
    #: и не может жить внутри ноты короче этого: вибрато тянут, а не мигают.
    vibrato_min_host_s: float = 0.50
    #: осколок появляется уже внутри ноты, а не на её атаке.
    vibrato_min_delay_s: float = 0.10


    #: DROP SHORT: ``safe`` (default), ``strict`` or ``off``.  The **last** stage of
    #: the cleanup, after MERGE, LEGATO, MIN_DUR and LEGATO-TOUCH have had their turn:
    #: a melodic note still shorter than the threshold there is not a note that could
    #: be saved by gluing or stretching, it is model debris.  ``safe`` deletes below
    #: half a unit (78 ms at 96.77 BPM), ``strict`` below the unit (155 ms), ``off``
    #: keeps everything.  Percussion is never touched (a hit is short by nature), and
    #: neither is a note in a tremolo run or a member of a chord — see
    #: :func:`sunomidi_stemscribe.humanize.drop_short_notes`.
    drop_short: str = "safe"
    #: DROP SHORT: threshold of ``safe`` as a share of the unit.  Half a sixteenth is
    #: the boundary between a click and a note at every tempo.
    drop_short_share_safe: float = 0.5
    #: DROP SHORT: threshold of ``strict`` as a share of the unit — the whole sixteenth.
    drop_short_share_strict: float = 1.0

    #: SPLIT: divide a dense melodic stem into two tracks by note length —
    #: ``off`` (default, nothing changes), ``auto`` (see
    #: :attr:`split_duration_share`) or an explicit threshold in milliseconds.  A
    #: note at least that long is the accompaniment (``<stem>.acc``), a shorter one
    #: the melody (``<stem>.lead``).
    split_duration: str | float = "off"
    #: SPLIT: threshold of ``auto`` as a share of the unit: 1.5 sixteenths, clamped to
    #: ``split_duration_min_s..split_duration_max_s``.  Deliberately not scaled by
    #: :attr:`play_speed`: the line between a chord and a line is the music, not the
    #: hands that play it.
    split_duration_share: float = 1.5
    split_duration_min_s: float = 0.120
    split_duration_max_s: float = 0.600
    #: SPLIT: attacks within this window are one chord, and a chord is decided as a
    #: body by the median duration of its notes — otherwise a strum with a held top
    #: voice and short inner strings lands half in each track and comes back torn.
    split_chord_window_s: float = 0.015
    #: SPLIT: a stem that attacks less often than this (attacks per second) has no
    #: accompaniment to separate — a solo line of 837 notes is already one part.
    split_min_attack_rate: float = 2.0

    #: SPLIT BASIS: ``off`` (default), ``weights`` (the score model), ``median`` (two
    #: tracks at the stem's own median note length) or unset while
    #: :attr:`split_duration` is not ``off`` (the legacy length threshold).  The bases
    #: are mutually exclusive: one run has one answer to "how to divide".
    split_basis: str = "off"
    #: SPLIT BASIS: weights of the five features of the score; sum 1.0.
    split_weights: SplitWeights = field(default_factory=SplitWeights)
    #: SPLIT BASIS: a note overlaps another when the shared stretch is at least this
    #: long.  A 20 ms floor keeps a butt joint (one note ends where the next starts)
    #: from counting as a chord.
    split_overlap_min_s: float = 0.020
    #: SPLIT BASIS: half-width of the **harmonic attack** window as a share of the
    #: unit: half a sixteenth.  At 96.77 BPM that is ≈78 ms — wide enough for an
    #: arpeggio or a roll, narrow enough not to join two beats.  This is the auxiliary
    #: feature; the main chord evidence is the overlap polyphony above, which has no
    #: window at all.
    split_harmony_share: float = 0.5
    split_harmony_min_s: float = 0.020
    split_harmony_max_s: float = 0.250
    #: SPLIT BASIS: the smallest distance between two group centres that is heard
    #: as a different part; below it the stem stays one track. The axis weights are
    #: read as contributions to the squared distance (``sqrt(w)`` scaling), so the
    #: distances are roughly twice the old ``w``-scaled ones: 0.25 here plays the role
    #: 0.15 played before the switch (the owner's song went 0.217 → 0.322 at k = 3).
    split_gap_min: float = 0.25
    #: SPLIT BASIS: every group must own at least this share of the stem's notes.
    split_group_share_min: float = 0.08
    #: SPLIT BASIS: how many perturbed re-fits decide whether a split is stable.
    #: Zero switches the check off.
    split_stability_runs: int = 5
    #: SPLIT BASIS: the share of notes that must keep their role under those
    #: perturbations; below it the stem stays one track and the sidecar says why.
    split_stability_min: float = 0.90
    #: SPLIT BASIS: most tracks a stem is divided into (1–3).
    split_max_groups: int = 3
    #: писать матрицу признаков по нотам стема в humanize.json; блок split.features —
    #: диагностика, на длинном плотном треке это сотни КБ.
    split_write_features: bool = True
    #: SPLIT BASIS ``median``: the **short** half is stretched to this share of the
    #: stem's own minimum note.  The owner's second listening: "+20 %, чтобы обрубки
    #: стали нотами, а не исчезли" — a note that just missed the median is lengthened
    #: into a note, never deleted, and the half stops being a string of clicks.
    split_short_min_share: float = 1.20
    #: SPLIT BASIS ``median``: ...and never past this, the same 250 ms ceiling that
    #: caps ``min_duration`` for every profile: a note longer than a quarter second is
    #: not a short note any more, and the two halves would start to overlap.
    split_short_min_max_s: float = 0.250

    def __post_init__(self) -> None:
        for name in ("merge_min_s", "merge_max_s", "min_duration_min_s",
                     "min_duration_max_s", "min_gap_min_s", "min_gap_max_s",
                     "motor_floor_s"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.tremolo_series < 3:
            raise ValueError(f"tremolo_series must be >= 3, got {self.tremolo_series}")
        if self.tremolo_step_tolerance_s < 0.0:
            raise ValueError(
                "tremolo_step_tolerance_s must be >= 0, got "
                f"{self.tremolo_step_tolerance_s}"
            )
        if not 0.0 < self.legato_tail_share <= 2.0:
            raise ValueError(
                f"legato_tail_share must be in (0, 2], got {self.legato_tail_share}"
            )
        if not 0.0 < self.legato_trigger_share <= 2.0:
            raise ValueError(
                f"legato_trigger_share must be in (0, 2], got {self.legato_trigger_share}"
            )
        if self.merge_min_s >= self.merge_max_s:
            raise ValueError("merge_min_s must be smaller than merge_max_s")
        if not 0 <= self.merge_velocity_soft < self.merge_velocity_hard <= 127:
            raise ValueError(
                "velocity thresholds must satisfy 0 <= merge_velocity_soft < "
                f"merge_velocity_hard <= 127, got {self.merge_velocity_soft} and "
                f"{self.merge_velocity_hard}"
            )
        if self.merge_hard_gap_s <= 0.0:
            raise ValueError(
                f"merge_hard_gap_s must be positive, got {self.merge_hard_gap_s}"
            )
        if self.chord_window_s < 0.0:
            raise ValueError(f"chord_window_s must be >= 0, got {self.chord_window_s}")
        if self.min_duration_min_s >= self.min_duration_max_s:
            raise ValueError("min_duration_min_s must be smaller than min_duration_max_s")
        if self.min_gap_min_s >= self.min_gap_max_s:
            raise ValueError("min_gap_min_s must be smaller than min_gap_max_s")
        if not 0.0 < self.merge_share <= 1.0:
            raise ValueError(f"merge_share must be in (0, 1], got {self.merge_share}")
        if not 0.0 < self.min_duration_share <= 2.0:
            raise ValueError(
                f"min_duration_share must be in (0, 2], got {self.min_duration_share}"
            )
        if not 0.0 < self.min_gap_share <= 1.0:
            raise ValueError(f"min_gap_share must be in (0, 1], got {self.min_gap_share}")
        if not 0.0 <= self.quiet_percentile <= 100.0:
            raise ValueError(
                f"quiet_percentile must be in [0, 100], got {self.quiet_percentile}"
            )
        # A typo in the profile name must fail here, not silently produce a normal run.
        play_speed_multiplier(self.play_speed)
        if self.dense_attack_rate <= 0.0:
            raise ValueError(
                f"dense_attack_rate must be positive, got {self.dense_attack_rate}"
            )
        if self.dense_neighbour_window_s < 0.0:
            raise ValueError(
                "dense_neighbour_window_s must be >= 0, got "
                f"{self.dense_neighbour_window_s}"
            )
        if self.dense_window_s <= 0.0:
            raise ValueError(f"dense_window_s must be positive, got {self.dense_window_s}")
        if self.align and self.align_grid < 1:
            raise ValueError(f"align_grid must be >= 1, got {self.align_grid}")
        if self.align_max_shift_s <= 0.0:
            raise ValueError(
                f"align_max_shift_s must be positive, got {self.align_max_shift_s}"
            )
        if self.quantize not in QUANTIZE_MODES:
            expected = ", ".join(QUANTIZE_MODES)
            raise ValueError(f"quantize must be one of {expected}, got {self.quantize!r}")
        if not 0.0 < self.quantize_max_share <= 1.0:
            raise ValueError(
                f"quantize_max_share must be in (0, 1], got {self.quantize_max_share}"
            )
        if self.quantize_percussion not in QUANTIZE_PERCUSSION_MODES:
            expected = ", ".join(QUANTIZE_PERCUSSION_MODES)
            raise ValueError(
                f"quantize_percussion must be one of {expected}, "
                f"got {self.quantize_percussion!r}"
            )
        if self.key_filter not in KEY_FILTER_MODES:
            expected = ", ".join(KEY_FILTER_MODES)
            raise ValueError(
                f"key_filter must be one of {expected}, got {self.key_filter!r}"
            )
        if not 0.0 <= self.key_confidence_min <= 1.0:
            raise ValueError(
                f"key_confidence_min must be in [0, 1], got {self.key_confidence_min}"
            )
        if self.drop_short not in DROP_SHORT_MODES:
            expected = ", ".join(DROP_SHORT_MODES)
            raise ValueError(
                f"drop_short must be one of {expected}, got {self.drop_short!r}"
            )
        if not 0.0 < self.drop_short_share_safe < self.drop_short_share_strict <= 2.0:
            raise ValueError(
                "drop_short shares must satisfy 0 < safe < strict <= 2, got "
                f"{self.drop_short_share_safe} and {self.drop_short_share_strict}"
            )
        # A typo in the split threshold must fail here, not split at 0 ms.
        split_duration_ms(self.split_duration)
        if self.split_duration_share <= 0.0:
            raise ValueError(
                f"split_duration_share must be positive, got {self.split_duration_share}"
            )
        if not 0.0 < self.split_duration_min_s < self.split_duration_max_s:
            raise ValueError(
                "split_duration clamps must satisfy 0 < min < max, got "
                f"{self.split_duration_min_s} and {self.split_duration_max_s}"
            )
        if self.split_chord_window_s < 0.0:
            raise ValueError(
                f"split_chord_window_s must be >= 0, got {self.split_chord_window_s}"
            )
        if self.split_min_attack_rate <= 0.0:
            raise ValueError(
                f"split_min_attack_rate must be positive, got {self.split_min_attack_rate}"
            )
        if self.split_basis not in SPLIT_BASIS_MODES:
            expected = ", ".join(SPLIT_BASIS_MODES)
            raise ValueError(
                f"split_basis must be one of {expected}, got {self.split_basis!r}"
            )
        if self.split_basis != "off" and str(self.split_duration).strip().lower() != "off":
            raise ValueError(
                "split_basis and split_duration are mutually exclusive: choose "
                f"--split-basis {self.split_basis} or --split-duration "
                f"{self.split_duration}, not both"
            )
        if not 0.0 < self.split_overlap_min_s <= 0.5:
            raise ValueError(
                "split_overlap_min_s must be in (0, 0.5], got "
                f"{self.split_overlap_min_s}"
            )
        if not 1.0 <= self.split_short_min_share <= 2.0:
            raise ValueError(
                "split_short_min_share must be in [1, 2], got "
                f"{self.split_short_min_share}"
            )
        if not 0.0 < self.split_short_min_max_s <= 1.0:
            raise ValueError(
                "split_short_min_max_s must be in (0, 1], got "
                f"{self.split_short_min_max_s}"
            )
        if not 0.0 < self.split_harmony_share <= 2.0:
            raise ValueError(
                "split_harmony_share must be in (0, 2], got "
                f"{self.split_harmony_share}"
            )
        if not 0.0 < self.split_harmony_min_s < self.split_harmony_max_s:
            raise ValueError(
                "split harmony clamps must satisfy 0 < min < max, got "
                f"{self.split_harmony_min_s} and {self.split_harmony_max_s}"
            )
        if not 0.0 < self.split_gap_min <= 1.0:
            raise ValueError(
                f"split_gap_min must be in (0, 1], got {self.split_gap_min}"
            )
        if not 0.0 < self.split_group_share_min < 1.0:
            raise ValueError(
                "split_group_share_min must be in (0, 1), got "
                f"{self.split_group_share_min}"
            )
        if self.split_stability_runs < 0:
            raise ValueError(
                f"split_stability_runs must be >= 0, got {self.split_stability_runs}"
            )
        if not 0.0 < self.split_stability_min <= 1.0:
            raise ValueError(
                "split_stability_min must be in (0, 1], got "
                f"{self.split_stability_min}"
            )
        if not 1 <= self.split_max_groups <= 3:
            raise ValueError(
                f"split_max_groups must be 1..3, got {self.split_max_groups}"
            )

    # --- tempo-dependent thresholds -------------------------------------------

    def beat_s(self, bpm: float) -> float:
        """Seconds per beat; a missing tempo falls back to :data:`DEFAULT_BPM`."""
        tempo = float(bpm) if bpm and bpm > 0 else DEFAULT_BPM
        return 60.0 / tempo

    def sixteenth_s(self, bpm: float) -> float:
        """Seconds per sixteenth note at ``bpm`` — the **unit** of this profile."""
        return self.beat_s(bpm) / 4.0

    #: the unit of the whole stage is a sixteenth of a beat.
    unit_s = sixteenth_s

    def play_speed_k(self) -> float:
        """Multiplier ``k`` of the chosen :attr:`play_speed` profile."""
        return play_speed_multiplier(self.play_speed)

    def play_speed_name(self) -> str:
        """``slow``/``normal``/``fast`` for a named profile, ``custom`` for a number."""
        return play_speed_profile(self.play_speed)

    def scaled_unit_s(self, bpm: float) -> float:
        """The unit as this profile hears it: ``k`` sixteenths at ``bpm``.

        Only the note-length windows use this; the grid (``unit_s`` itself) stays the
        sixteenth of the song, because a profile changes the hands, not the bar.
        """
        return self.play_speed_k() * self.unit_s(bpm)

    def merge_gap_s(self, bpm: float) -> float:
        """Gap under which two same-pitch fragments are one press."""
        return _clamp(
            self.merge_share * self.scaled_unit_s(bpm), self.merge_min_s, self.merge_max_s
        )

    def min_duration_s(self, bpm: float) -> float:
        """Shortest note worth keeping, or the length a shorter one is stretched to."""
        return _clamp(
            self.min_duration_share * self.scaled_unit_s(bpm),
            self.min_duration_min_s,
            self.min_duration_max_s,
        )

    def min_gap_s(self, bpm: float) -> float:
        """Distance under which two attacks of one pitch are one attack.

        Deliberately *not* scaled by :attr:`play_speed`: two attacks 45 ms apart are
        one attack for every pair of hands, it is the ear's limit and not a profile.
        """
        return _clamp(self.min_gap_share * self.unit_s(bpm), self.min_gap_min_s, self.min_gap_max_s)

    def drop_short_threshold_s(self, bpm: float, mode: str | None = None) -> float | None:
        """Duration under which the short-note sweep deletes a melodic note.

        ``None`` for ``off``.  A share of the song's unit — half a sixteenth for
        ``safe`` (78 ms at 96.77 BPM), the whole sixteenth for ``strict`` (155 ms) —
        and *not* of :attr:`play_speed`'s stretched unit: the sweep runs last, on the
        same yardstick as ``short_share_of_sixteenth``, so a slow profile that already
        stretched every note it could reach is not allowed to lower the bar for the
        notes it could not reach.
        """
        chosen = self.drop_short if mode is None else mode
        if chosen == "off":
            return None
        if chosen == "safe":
            return self.drop_short_share_safe * self.unit_s(bpm)
        if chosen == "strict":
            return self.drop_short_share_strict * self.unit_s(bpm)
        expected = ", ".join(DROP_SHORT_MODES)
        raise ValueError(f"drop_short must be one of {expected}, got {chosen!r}")

    def legato_tail_s(self, bpm: float) -> float:
        """How far a clipped tail is carried when nothing follows it in the stem."""
        return _clamp(
            self.legato_tail_share * self.scaled_unit_s(bpm),
            self.min_duration_min_s,
            self.min_duration_max_s,
        )

    def legato_trigger_s(self, bpm: float) -> float:
        """Silence before the next attack under which a tail counts as clipped."""
        return self.legato_trigger_share * self.scaled_unit_s(bpm)

    def quantize_step_s(self, bpm: float, mode: str | None = None) -> float | None:
        """Grid step of the requested quantisation, or ``None`` when it is off."""
        selected = self.quantize if mode is None else mode
        if selected not in QUANTIZE_MODES:
            raise ValueError(f"quantize must be one of {', '.join(QUANTIZE_MODES)}, got {selected!r}")
        if selected == "off":
            return None
        division = 2 if selected == "1/8" else 4
        return self.unit_s(bpm) * (4.0 / division)

    def split_duration_s(self, bpm: float) -> float | None:
        """Length that divides a dense stem into accompaniment and melody.

        ``None`` when :attr:`split_duration` is ``off``.  ``auto`` is
        :attr:`split_duration_share` units — one and a half sixteenths — clamped to
        :attr:`split_duration_min_s`..:attr:`split_duration_max_s`; a number is an
        explicit threshold in milliseconds, taken exactly as typed.
        """
        fixed = split_duration_ms(self.split_duration)
        if fixed is not None:
            return fixed / 1000.0
        if str(self.split_duration).strip().lower() == "auto":
            return _clamp(
                self.split_duration_share * self.unit_s(bpm),
                self.split_duration_min_s,
                self.split_duration_max_s,
            )
        return None

    def split_duration_name(self, bpm: float) -> str:
        """``off``, ``auto`` or the explicit threshold of the value, in ms, as text."""
        fixed = split_duration_ms(self.split_duration)
        if fixed is not None:
            return f"{fixed:g}"
        return str(self.split_duration).strip().lower()

    def split_short_min_s(self, bpm: float) -> float:
        """Smallest note of the **short** half of ``--split-basis median``.

        The stem's own minimum note plus :attr:`split_short_min_share` — the owner's
        "+20 %, чтобы обрубки стали нотами, а не исчезли" — capped at
        :attr:`split_short_min_max_s` (250 ms).  At 96.77 BPM the strict profile is
        already at the cap (2 × 155 ms), so the two halves share one minimum; at a
        fast tempo (160 BPM: 187.5 ms) the short half is stretched to 225 ms while
        the long one is not.
        """
        return min(
            self.min_duration_s(bpm) * self.split_short_min_share,
            self.split_short_min_max_s,
        )

    def split_harmony_s(self, bpm: float) -> float:
        """Half-width of the harmonic-attack window of ``--split-basis weights``.

        Half a unit, clamped to 20–250 ms: ≈78 ms at 96.77 BPM.  Two attacks inside
        it whose pitches form a chord interval (3, 4, 5, 7, 8, 9, 12, 14, 15, 16
        semitones) read as one chord — the auxiliary vote for an arpeggiated or
        rolled chord.  The main chord evidence is :func:`split_polyphony`, which
        measures overlap and needs no window at all.
        """
        return _clamp(
            self.split_harmony_share * self.unit_s(bpm),
            self.split_harmony_min_s,
            self.split_harmony_max_s,
        )


@dataclass(slots=True, frozen=True)
class StemPolicy:
    """One policy of the cleanup for one *instrument*, not for the whole song.

    The owner's brief: "настройка по дефолту включена, что к other мы применяем все
    наши самые строгие фильтрации.  Это пэды.  Чем проще тем лучше" — the pads of
    ``other`` are a layer, not a part: whatever cannot be heard as a long clean note
    there is model debris, so ``other`` gets the whole arsenal.  A guitar or a piano
    plays grace notes and ornaments on purpose and must keep them, a bass is one line
    at a time and only the wrong pitch is debris, and the kit has no notes to
    lengthen at all.

    Every field is **optional**: ``None`` means "take the global value of the run",
    so a policy states only what its instrument needs and the rest of the stage stays
    one configuration.  Only the four knobs of :data:`STEM_POLICY_FIELDS` exist here;
    the motor ceiling, the velocity thresholds and the grid are properties of a hand
    and of a bar, not of an instrument.

    ``label`` names the policy in ``humanize.json`` (``strict``, ``soft``, ``bass``,
    ``none``): the sidecar says *which* policy a stem was run with, and two stems may
    share one label without being one key of the table.

    A typo in a mode or a profile fails here, at construction time, naming the
    accepted values — a silently different policy would rewrite the note text of a
    whole stem with nobody noticing.
    """

    #: name of the policy as written into ``humanize.json`` (``strict``, ``soft``...).
    label: str
    #: ``--play-speed`` of the hands: ``slow``/``normal``/``fast`` or a multiplier.
    play_speed: str | float | None = None
    #: ``--drop-short``: ``off``, ``safe`` or ``strict``.
    drop_short: str | None = None
    #: ``--key-filter``: ``off``, ``safe`` or ``strict``.
    key_filter: str | None = None
    #: ``--split-basis``: ``off`` or ``weights``.
    split_basis: str | None = None
    #: склеивать ли две ноты одной высоты в одну (MERGE). ``False`` для баса:
    #: повторный удар по той же струне/ноте — это ритм, и склейка съедает его
    #: целиком (измерено: 305 нот pyin → 110 после уборки). ``None`` — как в песне.
    merge_same_pitch: bool | None = None
    #: убирать полутоновые осколки вибрато у этого инструмента (гитара).
    vibrato_filter: bool | None = None
    #: lowest and highest MIDI pitch the instrument can physically play.  A note
    #: outside it is a harmonic the transcriber took for a fundamental (E7 on a
    #: guitar) and is dropped by the stage with ``out_of_range`` instead of being
    #: exported.  ``None`` is "anything goes" and is right for a synth layer.
    #:
    #: This knob is *not* one of :data:`STEM_POLICY_FIELDS`: those four are fields
    #: of :class:`HumanizeSettings` and are copied onto it by
    #: :meth:`StemPolicySettings.resolve`, while the register is physics of the
    #: instrument and is applied by the stage itself, stem by stem.
    pitch_range: tuple[int, int] | None = None
    #: divide this stem into two **source** tracks by vertical stacking —
    #: ``<stem>.rhythm`` (the notes that sound together: chords, strums, mutes) and
    #: ``<stem>.lead`` (the notes that sound alone) — with the numbers of
    #: :class:`GuitarSplitSettings`.  ``False`` (every row but the guitar of
    #: ``--preset two``) never divides a stem this way.
    #:
    #: Like :attr:`pitch_range` this is *not* one of :data:`STEM_POLICY_FIELDS`: it
    #: is not a knob of the notation cleanup but a statement about the *material* of
    #: the stem — two players were mixed into one source — and the stage reads it
    #: per stem, after every other step has run.
    split_simultaneity: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"stem policy label must be a non-empty string, got {self.label!r}")
        if self.pitch_range is not None:
            if not isinstance(self.pitch_range, (tuple, list)):
                raise ValueError(
                    f"stem policy pitch_range must be a (low, high) pair, got {self.pitch_range!r}"
                )
            low_high = tuple(self.pitch_range)
            if len(low_high) != 2:
                raise ValueError(
                    f"stem policy pitch_range must be a (low, high) pair, got {self.pitch_range!r}"
                )
            low, high = low_high
            if not isinstance(low, int) or not isinstance(high, int):
                raise ValueError(
                    f"stem policy pitch_range must hold two MIDI numbers, got {self.pitch_range!r}"
                )
            if not 0 <= low < high <= 127:
                raise ValueError(
                    "stem policy pitch_range must satisfy 0 <= low < high <= 127, "
                    f"got {low}..{high}"
                )
            if not isinstance(self.pitch_range, tuple):  # a list is accepted, normalised
                object.__setattr__(self, "pitch_range", (low, high))
        if self.play_speed is not None:
            play_speed_multiplier(self.play_speed)  # a typo must fail here
        if self.drop_short is not None and self.drop_short not in DROP_SHORT_MODES:
            expected = ", ".join(DROP_SHORT_MODES)
            raise ValueError(
                f"stem policy drop_short must be one of {expected}, got {self.drop_short!r}"
            )
        if self.key_filter is not None and self.key_filter not in KEY_FILTER_MODES:
            expected = ", ".join(KEY_FILTER_MODES)
            raise ValueError(
                f"stem policy key_filter must be one of {expected}, got {self.key_filter!r}"
            )
        if self.split_basis is not None and self.split_basis not in SPLIT_BASIS_MODES:
            expected = ", ".join(SPLIT_BASIS_MODES)
            raise ValueError(
                f"stem policy split_basis must be one of {expected}, got {self.split_basis!r}"
            )
        if not isinstance(self.split_simultaneity, bool):
            raise ValueError(
                "stem policy split_simultaneity must be a bool, "
                f"got {self.split_simultaneity!r}"
            )

    def values(self) -> dict[str, Any]:
        """The knobs this policy actually sets — the ``None`` ones left out."""
        return {
            name: getattr(self, name)
            for name in STEM_POLICY_FIELDS
            if getattr(self, name) is not None
        }

    def is_empty(self) -> bool:
        """Whether the policy sets nothing at all (``drums``: no policy, by design)."""
        return (
            not self.values()
            and self.pitch_range is None
            and not self.split_simultaneity
        )

    def as_dict(self) -> dict[str, Any]:
        """The policy as written into ``humanize.json``: its label and its knobs."""
        return {"label": self.label, **self.values()}


#: ``other`` and every pad of it: the strictest of everything.  The owner's words —
#: "это пэды, чем проще тем лучше": a layer has no fast notes and no ornaments worth
#: keeping, so the hands get the widest clamps (k = 2.0: a 250 ms minimum note, a
#: wider merge and legato), every note outside the key goes, every note still short
#: after the cleanup goes, and the stem is divided by the weighted model so that the
#: pad, the chords and the lead line end up on separate tracks.  The goal is the
#: fewest notes that still sound like the layer: long, clean, in key.
STRICT_STEM_POLICY: Final[StemPolicy] = StemPolicy(
    "strict",
    play_speed=2.0,
    drop_short="strict",
    key_filter="strict",
    split_basis="weights",
)

#: ``guitar`` and ``piano``: the soft hand.  Both play ornaments — grace notes, a
#: rolled chord, a hammer-on — and those are the music, not debris, so nothing is
#: lengthened (``normal``), only a short *and* quiet out-of-scale note is dropped
#: (``safe``/``safe``), and the stem keeps every melisma it was played with.
#:
#: The register is the one thing the two instruments do **not** share: a guitar
#: stops at E6 (MIDI 88, the 24th fret of the high E) and a piano runs A0..C8.  A
#: guitar note above E6 is never a guitar note — it is a harmonic of the string
#: basic-pitch mistook for a fundamental (the guitar stem of ``track3`` came back
#: with F#2–E7, and 2637 Hz cannot be played on the instrument), so the stage cuts
#: it with ``out_of_range`` instead of exporting it.
GUITAR_PITCH_RANGE: Final[tuple[int, int]] = (40, 88)   # E2..E6
PIANO_PITCH_RANGE: Final[tuple[int, int]] = (21, 108)   # A0..C8
BASS_PITCH_RANGE: Final[tuple[int, int]] = (24, 60)     # C1..C4: drop-D бас играет D1 (26)

SOFT_STEM_POLICY: Final[StemPolicy] = StemPolicy(
    "soft",
    play_speed="normal",
    drop_short="safe",
    key_filter="safe",
    pitch_range=GUITAR_PITCH_RANGE,
)

#: ``guitar``: та же мягкая рука, но с выключением полутоновых осколков вибрато.
#: Вибрато качается на полтона, и basic-pitch выдаёт верх качания отдельными
#: короткими нотами — на слух это «нота мимо лада». У пианино вибрато нет,
#: поэтому у него правило выключено.
GUITAR_STEM_POLICY: Final[StemPolicy] = StemPolicy(
    "soft",
    play_speed="normal",
    drop_short="safe",
    key_filter="safe",
    pitch_range=GUITAR_PITCH_RANGE,
    vibrato_filter=True,
)

#: ``piano``: the same soft hand on a much wider keyboard.  A separate object only
#: because of the register — the four cleanup knobs are the soft row of the table.
PIANO_STEM_POLICY: Final[StemPolicy] = StemPolicy(
    "soft",
    play_speed="normal",
    drop_short="safe",
    key_filter="safe",
    pitch_range=PIANO_PITCH_RANGE,
)

#: ``bass``: the slow hand, the strict ear.  One note at a time and no room to play
#: fast (``slow``, k = 1.25), a wrong pitch is a wrong pitch whatever its length
#: (``strict`` key filter), but the sweep stays ``safe``: a short bass note is often
#: a real ghost note under the groove.  No split — ``bass`` is one line by definition.
#: E1..C4 is the same register M4 flags, now enforced: a bass note above C4 is a
#: harmonic of the line, not the line.
BASS_STEM_POLICY: Final[StemPolicy] = StemPolicy(
    "bass",
    play_speed="slow",
    drop_short="safe",
    key_filter="smart",
    pitch_range=BASS_PITCH_RANGE,
    merge_same_pitch=False,
)

#: ``other`` under ``--preset two``: the strict profile of the table — the widest
#: clamps, every out-of-key note gone, every stub swept — but divided by its **own
#: median note length** into exactly two tracks, ``other.long`` and ``other.short``.
#: No k-means and no k: the owner's second listening asked for two halves and got
#: them ("одна строжайшая и длинные ноты, вторая короткие ноты и тоже строгая").
TWO_OTHER_POLICY: Final[StemPolicy] = StemPolicy(
    "strict-two",
    play_speed=2.0,
    drop_short="strict",
    key_filter="strict",
    split_basis="median",
)

#: ``guitar`` under ``--preset two``: the soft hand of the table, two steps stricter,
#: and divided by **vertical stacking** into ``guitar.rhythm``/``guitar.lead``.
#: The owner's "можем чуть строже гитару парсить", measured against the first ``two``
#: run: the hands are slower (k = 1.5, so the minimum note and the merge window widen)
#: and the key filter goes ``strict`` — on a guitar solo a note outside the scale is
#: more often a harmonic the model read as a pitch than a blue note meant by the
#: player.  The sweep stays ``strict`` as before, and the register is the guitar's
#: E2..E6, which is what actually removes the impossible high notes of the stem.
#:
#: ``split_simultaneity`` is the owner's third listening: the guitar stem of a real
#: record holds a rhythm guitar *and* a solo, and the two are told apart by the
#: **vertical** — a chord sounds together, a solo note sounds alone — not by length
#: (:class:`GuitarSplitSettings`).  The row is the only one in the project that asks
#: for it, so ``full`` and ``simple`` never divide a guitar.
TWO_GUITAR_POLICY: Final[StemPolicy] = StemPolicy(
    "strict-guitar",
    play_speed=1.5,
    drop_short="strict",
    key_filter="strict",
    pitch_range=GUITAR_PITCH_RANGE,
    split_simultaneity=True,
)

#: ``drums``: no policy at all.  A hit is short by nature, has no length to stretch
#: and no key to be wrong in, so the stage's global settings (and the percussion
#: quantisation) are already everything the kit needs; an empty policy says that
#: out loud in the sidecar instead of quietly inheriting a melodic rule.
NO_STEM_POLICY: Final[StemPolicy] = StemPolicy("none")

#: The owner's table: instrument -> policy.  Looked up by the exact stem name and
#: then by its base (``other.pad`` -> ``other``, ``guitar.lead`` -> ``guitar``), so a
#: stem that the split stage divided keeps the policy of the stem it came from.
DEFAULT_STEM_POLICIES: Final[dict[str, StemPolicy]] = {
    "other": STRICT_STEM_POLICY,
    "other.pad": STRICT_STEM_POLICY,
    "pad": STRICT_STEM_POLICY,
    "guitar": GUITAR_STEM_POLICY,
    "piano": PIANO_STEM_POLICY,
    "bass": BASS_STEM_POLICY,
    "drums": NO_STEM_POLICY,
}


def stem_policies_enabled(value: bool | str) -> bool:
    """``True`` for ``on``/``True``, ``False`` for ``off``/``False``, else raise."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text not in STEM_POLICY_MODES:
        expected = ", ".join(STEM_POLICY_MODES)
        raise ValueError(f"stem policies must be one of {expected}, got {value!r}")
    return text == "on"


def preset_mode(value: str) -> str:
    """The canonical name of ``--preset``; a typo is a :class:`ValueError`."""
    text = str(value).strip().lower()
    if text not in PRESET_MODES:
        expected = ", ".join(PRESET_MODES)
        raise ValueError(f"preset must be one of {expected}, got {value!r}")
    return text


def preset_stem_policies(preset: str) -> dict[str, StemPolicy]:
    """The instrument -> policy table a preset runs with.

    ``full`` and ``simple`` run the owner's table of :data:`DEFAULT_STEM_POLICIES`
    unchanged — those two presets only move the global split base.  ``two`` is the
    exception: its whole point is a *different* row for ``other`` (the strictest
    profile, divided by the median instead of by the weighted model) and a stricter
    row for ``guitar`` that also asks for the vertical split into its two sources
    (:attr:`StemPolicy.split_simultaneity`), so the table is rebuilt around those two
    instruments.  ``bass``, ``drums``, ``piano`` and the ``pad`` aliases keep their
    rows from the default table.

    A fresh ``dict`` is returned every time: a policy table is mutable and shared
    modules must not edit the module-level one behind each other's back.
    """
    table = dict(DEFAULT_STEM_POLICIES)
    if preset_mode(preset) != "two":
        return table
    for stem in ("other", "other.pad", "pad"):
        table[stem] = TWO_OTHER_POLICY
    table["guitar"] = TWO_GUITAR_POLICY
    return table


def preset_block(preset: str) -> dict[str, Any]:
    """The ``preset`` block of ``humanize.json`` and ``meta.json``.

    The owner asked for the chosen preset to be *written down*, not only heard in
    the track count: a folder keeps the answer to "why are there four tracks here
    and seven there" long after the command line is gone.  ``split_basis`` is what
    the preset pins for every stem (``off`` for ``simple``), the base it makes
    ``other`` use (``median`` for ``two``) and ``None`` when the preset leaves the
    base to the per-stem table, as ``full`` does.
    """
    name = preset_mode(preset)
    bases = {"simple": "off", "two": "median"}
    return {
        "name": name,
        "description": PRESET_DESCRIPTIONS.get(name, ""),
        "split_basis": bases.get(name),
        "splits_stems": name != "simple",
    }


@dataclass(slots=True, frozen=True)
class StemResolution:
    """What one stem ends up running with — the ``stem_policies`` row of a stem.

    ``policy`` is the label of the policy that applied (``None`` when the table has
    nothing for this stem), ``settings`` the :class:`HumanizeSettings` the stage must
    use for it, ``fields`` the knobs the policy actually set, and
    ``overridden_fields`` the knobs a command-line flag had already fixed — those a
    policy may not touch, and the sidecar says so instead of silently disagreeing
    with the flag the owner typed.
    """

    policy: str | None
    settings: HumanizeSettings
    fields: dict[str, Any] = field(default_factory=dict)
    overridden_fields: tuple[str, ...] = ()

    @property
    def applied(self) -> bool:
        """Whether the policy changed at least one knob of this stem."""
        return bool(self.fields)

    @property
    def overridden(self) -> bool:
        """Whether a command-line flag kept the policy from setting a knob."""
        return bool(self.overridden_fields)


@dataclass(slots=True)
class StemPolicySettings:
    """The per-stem policy table and the switch of the whole feature.

    ``enabled`` is ``--stem-policies on`` (the default); ``policies`` is the table;
    ``overrides`` names the :class:`HumanizeSettings` fields the owner fixed on the
    command line.  A flag always beats a policy: if ``--play-speed 1.2`` was typed, no
    policy changes the profile, and the stem's row in ``humanize.json`` carries
    ``overridden_fields: ["play_speed"]`` so the run explains itself.
    """

    #: ``--stem-policies on`` — the default: the table decides, per stem.
    enabled: bool = True
    #: instrument -> policy; a copy of :data:`DEFAULT_STEM_POLICIES` unless replaced.
    policies: dict[str, StemPolicy] = field(
        default_factory=lambda: dict(DEFAULT_STEM_POLICIES)
    )
    #: fields fixed by a command-line flag; a policy must not overrule them.
    overrides: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise :class:`ValueError` for a table that cannot be used."""
        if not isinstance(self.policies, dict):
            raise ValueError(
                f"stem policies must be a mapping of stem -> StemPolicy, got {self.policies!r}"
            )
        for stem, policy in self.policies.items():
            if not isinstance(stem, str) or not stem.strip():
                raise ValueError(f"stem policy key must be a non-empty stem name, got {stem!r}")
            if not isinstance(policy, StemPolicy):
                raise ValueError(
                    f"stem policy of {stem!r} must be a StemPolicy, got {policy!r}"
                )
        unknown = set(self.overrides) - set(STEM_POLICY_FIELDS)
        if unknown:
            expected = ", ".join(STEM_POLICY_FIELDS)
            raise ValueError(
                f"unknown overridden fields {sorted(unknown)}; expected any of {expected}"
            )

    def for_stem(self, stem: str) -> StemPolicy | None:
        """The policy of ``stem``: exact name first, then the stem before its dot."""
        policy = self.policies.get(stem)
        if policy is not None:
            return policy
        base = stem.split(".", 1)[0]
        if base != stem:
            return self.policies.get(base)
        return None

    def with_overrides(self, *names: str) -> StemPolicySettings:
        """A copy with ``names`` locked against the policies (the flags that were set)."""
        return replace(self, overrides=frozenset(names))

    def resolve(self, stem: str, humanize: HumanizeSettings) -> StemResolution:
        """Effective settings of ``stem``: the global tree, then the policy on top.

        ``None`` fields of the policy inherit the global value, a field named in
        :attr:`overrides` stays global, and so does ``split_basis`` when the legacy
        ``--split-duration`` is on — the two bases are mutually exclusive, and a
        policy may not turn a run the owner configured into an invalid one.
        """
        policy = self.for_stem(stem) if self.enabled else None
        if policy is None:
            return StemResolution(None, humanize)
        changes: dict[str, Any] = {}
        locked: list[str] = []
        legacy_split = str(humanize.split_duration).strip().lower() != "off"
        for name, value in policy.values().items():
            if name in self.overrides:
                locked.append(name)
                continue
            if name == "split_basis" and value != "off" and legacy_split:
                locked.append(name)
                continue
            changes[name] = value
        settings = replace(humanize, **changes) if changes else humanize
        return StemResolution(
            policy.label,
            settings,
            changes,
            tuple(sorted(locked)),
        )


#: Движки баса: правила basic-pitch (``classic``) и поток основного тона (``pyin``).
BASS_ENGINES: tuple[str, ...] = ("classic", "pyin")


@dataclass(slots=True, frozen=True)
class CandidateSettings:
    """Кандидатный проход: второй, «черновой» файл рядом с играбельным.

    Низкий порог находит больше нот и больше атак, но и мусора; поэтому
    кандидаты фильтруются по поддержке в аудио. Смысл — показать владельцу то,
    что модель слышала, но что правила уборки всё равно снимут.
    """

    enabled: bool = False
    #: Пороги basic-pitch: ниже обычных (0.5/0.3), иначе проход бесполезен.
    onset_threshold: float = 0.3
    frame_threshold: float = 0.2
    min_note_ms: float = 30.0
    #: Атака в аудио ближе этого — нота считается поддержанной.
    support_tol_s: float = 0.05
    #: Нота длиннее этого остаётся даже без поддержки: это явно сыгранное.
    support_min_len_s: float = 0.30

    def __post_init__(self) -> None:
        if not 0.0 < self.onset_threshold <= 1.0 or not 0.0 < self.frame_threshold <= 1.0:
            raise ValueError("candidate thresholds must be in (0, 1]")
        if self.min_note_ms <= 0.0 or self.support_min_len_s <= 0.0:
            raise ValueError("candidate lengths must be positive")


@dataclass(slots=True, frozen=True)
class BassSettings:
    """Настройки басового пути по основному тону (см. :mod:`sunomidi_stemscribe.bass`).

    Бас монофонический, и это единственный стем, где питч-трекер честнее
    полифонической модели: basic-pitch на басу переоценивает ноты вдвое.
    """

    #: ``pyin`` — поток основного тона (по умолчанию), ``classic`` — basic-pitch.
    engine: str = "pyin"
    #: Диапазон основного тона: от контрабасового E1 до верха баса.
    fmin_hz: float = 30.0
    fmax_hz: float = 220.0
    #: Кадр и шаг питч-трекера: 256 при 22.05 кГц — 11.6 мс, точнее не нужно.
    hop_length: int = 256
    frame_length: int = 2048
    #: Пауза, после которой нота считается законченной.
    join_gap_s: float = 0.030
    #: Короче этого — щелчок трекера, а не нота.
    min_len_s: float = 0.040
    #: Детектор атак для повторных ударов той же ноты.
    onset_hop: int = 256
    onset_delta: float = 0.10
    onset_wait: int = 4
    #: Запас от краёв ноты: ближе к атаке удар не режет.
    split_margin_s: float = 0.050

    def __post_init__(self) -> None:
        if self.engine not in BASS_ENGINES:
            expected = ", ".join(BASS_ENGINES)
            raise ValueError(f"bass engine must be one of {expected}, got {self.engine!r}")
        if not 0.0 < self.fmin_hz < self.fmax_hz:
            raise ValueError(
                f"need 0 < fmin_hz < fmax_hz, got {self.fmin_hz} and {self.fmax_hz}"
            )
        if self.min_len_s <= 0.0 or self.join_gap_s < 0.0 or self.split_margin_s < 0.0:
            raise ValueError("min_len_s must be positive, gaps cannot be negative")


@dataclass(slots=True)
class Settings:
    """Full configuration of one pipeline run."""

    models: ModelSettings = field(default_factory=ModelSettings)
    velocity: VelocitySettings = field(default_factory=VelocitySettings)
    conflicts: ConflictSettings = field(default_factory=ConflictSettings)
    drums: DrumSettings = field(default_factory=DrumSettings)
    melodic: MelodicSettings = field(default_factory=MelodicSettings)
    #: бас отдельно: монофонический инструмент, свой путь по основному тону.
    bass: BassSettings = field(default_factory=BassSettings)
    #: кандидатный проход: второй файл рядом с играбельным (по флагу).
    candidates: CandidateSettings = field(default_factory=CandidateSettings)
    #: auto-skip of stems with no content (RMS/peak floors), any stem.
    gate: StemGateSettings = field(default_factory=StemGateSettings)
    humanize: HumanizeSettings = field(default_factory=HumanizeSettings)
    #: per-stem policies of the notation cleanup (``--stem-policies``, on by default).
    stem_policies: StemPolicySettings = field(default_factory=StemPolicySettings)
    #: ``--preset``: ``full`` (the default) divides a dense melodic stem by the
    #: weighted model, ``simple`` runs the four-track mode and ``two`` the six-track
    #: one — ``other`` split into ``other.long``/``other.short`` at its median length
    #: and ``guitar`` split into ``guitar.rhythm``/``guitar.lead`` by the vertical, both
    #: by the table, the policies on (see :data:`PRESET_MODES`).  The preset only
    #: touches the split base and, for ``two``, two rows of the policy table
    #: (:func:`preset_stem_policies`); every other knob is the flag's or the table's.
    preset: str = DEFAULT_PRESET
    #: тональность, заданная владельцем (``--key G#m``); ``None`` — считать машиной.
    #: Ручной ответ главнее машинного: от лада зависит, какие ноты удалит фильтр.
    key_override: str | None = None
    #: считать тональность по гармоническим стемам (бас, other, гитара, пианино),
    #: а не по миксу с вокалом и барабанами.
    key_from_stems: bool = True

    #: tunables of the vertical split of a guitar stem into its two sources
    #: (:func:`sunomidi_stemscribe.humanize.split_by_simultaneity`).  Only a policy row that
    #: asks for the split (:attr:`StemPolicy.split_simultaneity` — the guitar of
    #: ``--preset two``) reads them; the numbers land in the ``guitar_split`` block.
    guitar_split: GuitarSplitSettings = field(default_factory=GuitarSplitSettings)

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

    #: split the drum stem into kick/snare/toms/hihat/cymbals with a model.
    #: Off: that model does not exist in this project (licences, see
    #: docs/model-notes.md §6). The M3 classifier handles the whole stem, so
    #: splitting stays an option for the day a trainable separator lands.
    split_drums: bool = False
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
        if self.preset not in PRESET_MODES:
            expected = ", ".join(PRESET_MODES)
            raise ValueError(f"unknown preset {self.preset!r}; expected one of {expected}")
        if self.preset == "simple" and self.humanize.split_basis != "off":
            # ``simple`` promises four tracks: a base other than ``off`` would divide
            # a stem and break that promise.  The flag conflict is caught earlier, in
            # from_cli (with a hint); this is the guard for a programmatic Settings.
            raise ValueError(
                "preset 'simple' never divides a stem: split_basis must be 'off', "
                f"got {self.humanize.split_basis!r}"
            )
        if self.preset == "two":
            # ``two`` promises six tracks, and its divisions live on the table rows
            # (``other`` by the median, ``guitar`` by the vertical), not in the global
            # tree: a global base would divide every dense stem and the promise would
            # be broken twice over.
            if self.humanize.split_basis != "off":
                raise ValueError(
                    "preset 'two' divides only 'other', on its table row: the global "
                    f"split_basis must be 'off', got {self.humanize.split_basis!r}"
                )
            other = self.stem_policies.for_stem("other")
            if other is None or other.split_basis != "median":
                raise ValueError(
                    "preset 'two' divides 'other' by its own median length: the policy "
                    "table must carry the 'median' row of 'other' — use "
                    "Settings.from_cli(preset='two') or preset_stem_policies('two'), "
                    f"got {None if other is None else other.split_basis!r}"
                )
            if not self.stem_policies.enabled:
                # The division *is* the table row: with the table off there is nothing
                # left of the preset but four tracks and a name that promises five.
                raise ValueError(
                    "preset 'two' needs the per-stem policies: --stem-policies off would "
                    "leave 'other' undivided"
                )
        if self.humanize.quantize not in QUANTIZE_MODES:
            expected = ", ".join(QUANTIZE_MODES)
            raise ValueError(
                f"unknown quantize mode {self.humanize.quantize!r}; expected one of {expected}"
            )
        if self.humanize.quantize_percussion not in QUANTIZE_PERCUSSION_MODES:
            expected = ", ".join(QUANTIZE_PERCUSSION_MODES)
            raise ValueError(
                f"unknown percussion quantize mode {self.humanize.quantize_percussion!r}; "
                f"expected one of {expected}"
            )
        if self.humanize.key_filter not in KEY_FILTER_MODES:
            expected = ", ".join(KEY_FILTER_MODES)
            raise ValueError(
                f"unknown key filter mode {self.humanize.key_filter!r}; "
                f"expected one of {expected}"
            )
        if self.humanize.drop_short not in DROP_SHORT_MODES:
            expected = ", ".join(DROP_SHORT_MODES)
            raise ValueError(
                f"unknown drop-short mode {self.humanize.drop_short!r}; "
                f"expected one of {expected}"
            )
        self.humanize.play_speed_k()  # a typo in the profile name is a usage error
        self.humanize.split_duration_s(DEFAULT_BPM)  # so is a typo in the split mode
        self.stem_policies.validate()
        # Every policy must resolve against the global tree: a policy that fights a
        # flag (``--split-duration`` next to ``split_basis``) is caught here, before a
        # single stem is transcribed.
        for stem in self.stem_policies.policies:
            self.stem_policies.resolve(stem, self.humanize)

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

    # --- construction ----------------------------------------------------------

    def with_overrides(self, **changes: Any) -> Settings:
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)

    @classmethod
    def from_cli(cls, *, out: Path | None = None, device: str = "auto", jobs: int = 1,
                 force: bool = False, model: str | None = None,
                 segment: int | None = None, quantize: str | None = None,
                 key_filter: str | None = None,
                 quantize_percussion: str | None = None,
                 drop_short: str | None = None,
                 play_speed: str | float | None = None,
                 split_duration: str | float | None = None,
                 split_basis: str | None = None,
                 stem_policies: str | None = None,
                 preset: str | None = None,
                 candidates: bool | None = None,
                 key_override: str | None = None,
                 key_from_stems: bool | None = None,
                 vibrato_filter: str | None = None,
                 vibrato_ratio: float | None = None,
                 vibrato_overlap: float | None = None,
                 vibrato_max_short_ms: float | None = None) -> Settings:
        """Build settings from already-parsed command line options.

        A cleanup flag that was typed locks its field against the per-stem policies
        (``--play-speed`` stays the profile of every stem, whatever the table says),
        and the sidecar says which fields a flag took away from a policy.

        ``--preset simple`` is the owner's shorthand for a *combination*: it pins the
        split base to ``off`` for every stem — the same lock ``--split-basis off``
        takes, so the table's ``weights`` of ``other`` cannot come back — and leaves
        ``play_speed``, ``drop_short``, ``key_filter`` and the rest untouched.  Asking
        for the weighted base in the same command is a contradiction, not a
        preference, so it is refused with a hint instead of quietly winning either way.

        ``--preset two`` rebuilds the policy table instead (:func:`preset_stem_policies`):
        ``other`` keeps the strictest profile but is divided by its own median note
        length into ``other.long``/``other.short``, ``guitar`` gets the stricter row,
        and the global base stays ``off`` — the division is the table's, so it is *not*
        locked here (a lock would rob ``other`` of its ``median`` row).  Any dividing
        base typed next to it is refused for the same reason as under ``simple``.
        """
        settings = cls()
        if out is not None:
            settings.out_dir = Path(out).expanduser()
        settings.device = device
        settings.jobs = jobs
        settings.force = force
        settings.segment = segment
        if model is not None:
            settings.models = replace(settings.models, separator=model)
        if quantize is not None:
            settings.humanize = replace(settings.humanize, quantize=quantize)
        if quantize_percussion is not None:
            settings.humanize = replace(
                settings.humanize, quantize_percussion=quantize_percussion
            )
        mode = DEFAULT_PRESET if preset is None else preset_mode(preset)
        locked: list[str] = []
        if key_filter is not None:
            settings.humanize = replace(settings.humanize, key_filter=key_filter)
            locked.append("key_filter")
        if drop_short is not None:
            settings.humanize = replace(settings.humanize, drop_short=drop_short)
            locked.append("drop_short")
        if play_speed is not None:
            settings.humanize = replace(settings.humanize, play_speed=play_speed)
            locked.append("play_speed")
        if split_duration is not None:
            settings.humanize = replace(settings.humanize, split_duration=split_duration)
        if split_basis is not None:
            settings.humanize = replace(settings.humanize, split_basis=split_basis)
            locked.append("split_basis")
        if candidates is not None:
            # Кандидатный проход — второй файл рядом, он не меняет раскладку
            # обычных дорожек, поэтому политик не касается.
            settings.candidates = replace(settings.candidates, enabled=bool(candidates))
        if key_override is not None:
            # Проверяем запись сразу: опечатка в тональности не должна дожить до
            # фильтра по ладу, который по ней удаляет ноты.
            from .rhythm import parse_key  # noqa: PLC0415

            parse_key(key_override)
            settings.key_override = str(key_override)
        if key_from_stems is not None:
            settings.key_from_stems = bool(key_from_stems)
        if vibrato_filter is not None:
            # Явный --vibrato сильнее политики: если владелец сказал «выключить»,
            # гитарная строка таблицы не должна включать правило обратно.
            enabled = str(vibrato_filter).strip().lower() in {"on", "true", "1", "да"}
            settings.humanize = replace(settings.humanize, vibrato_filter=enabled)
            locked.append("vibrato_filter")
        if vibrato_ratio is not None:
            settings.humanize = replace(settings.humanize, vibrato_ratio=float(vibrato_ratio))
        if vibrato_overlap is not None:
            settings.humanize = replace(
                settings.humanize, vibrato_overlap_share=float(vibrato_overlap)
            )
        if vibrato_max_short_ms is not None:
            settings.humanize = replace(
                settings.humanize, vibrato_max_short_s=float(vibrato_max_short_ms) / 1000.0
            )
        if mode == "simple":
            if settings.humanize.split_basis != "off":
                raise UsageError(
                    "пресет simple не делит ни один стем, а --split-basis "
                    f"{settings.humanize.split_basis} просит деления",
                    hint=(
                        "уберите --split-basis weights: simple уже выключает деление "
                        "у всех стемов; или возьмите --preset full, если other нужно "
                        "делить на chords/lead/pad"
                    ),
                )
            if str(settings.humanize.split_duration).strip().lower() != "off":
                # The legacy duration base divides too, so it breaks the same promise.
                raise UsageError(
                    "пресет simple не делит ни один стем, а --split-duration "
                    f"{settings.humanize.split_duration} просит деления по длине",
                    hint=(
                        "уберите --split-duration: simple уже выключает деление у "
                        "всех стемов; деление по длине осталось для совместимости и "
                        "работает только с --preset full"
                    ),
                )
            # The preset pins the base for every stem against the table: the same
            # lock the explicit ``--split-basis off`` takes, so that ``other`` keeps
            # its strict profile but stays one track.
            locked.append("split_basis")
        elif mode == "two":
            if settings.humanize.split_basis != "off":
                raise UsageError(
                    "пресет two делит other по его собственной медианной длине, "
                    f"а --split-basis {settings.humanize.split_basis} просит другое",
                    hint=(
                        "уберите --split-basis: two уже делит other на long/short по "
                        "медиане; глобальный --split-basis поделил бы и гитару и дал "
                        "бы шесть дорожек.  Если нужно деление по весам — --preset full"
                    ),
                )
            if str(settings.humanize.split_duration).strip().lower() != "off":
                raise UsageError(
                    "пресет two делит other по медианной длине, а --split-duration "
                    f"{settings.humanize.split_duration} просит деление по порогу",
                    hint=(
                        "уберите --split-duration: деление по длине осталось для "
                        "совместимости и работает только с --preset full"
                    ),
                )
            # The global base stays ``off`` and is deliberately *not* locked: the
            # division of ``other`` is the ``median`` row of the table, and a lock on
            # ``split_basis`` would keep that row from applying (see StemPolicySettings
            # .resolve).  The table itself is what this preset rebuilds below.
            if stem_policies is not None and not stem_policies_enabled(stem_policies):
                # ``two`` is not a set of global knobs: its whole answer lives on the
                # ``other`` row of the table, so switching the table off would silently
                # hand back four tracks instead of five.
                raise UsageError(
                    "пресет two держится на политике стема other (медианное деление), "
                    "а --stem-policies off её выключает",
                    hint=(
                        "уберите --stem-policies off: без таблицы other не делится и "
                        "получится четыре дорожки; или возьмите --preset simple, если "
                        "нужны именно четыре"
                    ),
                )
        settings.preset = mode
        settings.stem_policies = replace(
            settings.stem_policies, policies=preset_stem_policies(mode)
        )
        if stem_policies is not None:
            settings.stem_policies = replace(
                settings.stem_policies, enabled=stem_policies_enabled(stem_policies)
            )
        settings.stem_policies = settings.stem_policies.with_overrides(*locked)
        return settings
