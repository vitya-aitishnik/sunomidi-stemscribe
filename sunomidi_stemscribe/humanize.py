"""Stage 5.5 — make the exported note text sound like a player, not like the model.

The owner listened to the first full MIDI of the test recording and reported
three things, and every one of them was confirmed by measurement on
``out_test/sample``:

1. **The kit does not sit with the bass and the piano.**  Measured against the
   1/16 grid, every stem carries its own model latency (drums ≈ +5 ms, bass
   ≈ +6 ms, other ≈ +20 ms on the tracked grid), and a few milliseconds of it
   between tracks is heard as a sloppy band.  → :func:`align_stems`
2. **One press comes out as three.**  A held note is returned as fragments with
   20–80 ms of silence between them: on the test song 171 such pairs in bass and
   696 in ``other``.  → :func:`merge_fragments`
3. **The notes are too short for the tempo.**  A 15 ms note is not playing, it is
   model debris; how short is too short depends on BPM, not on a constant.
   → :func:`enforce_min_duration` and the tempo-derived thresholds of
   :class:`~sunomidi_stemscribe.config.HumanizeSettings`.

The second listening pass fixed the *profile*: the owner does not want every
nuance of the model kept, he wants **an amateur who can play**.  A note must start
where the count says, and it must last without a hole in the middle; a long note is
easier to trim in a DAW than a row of fragments to glue back together.  So the
rules are, in order (this order is the contract — see below):

1. **REGISTER** (melodic, a stem whose policy states ``pitch_range``) — a note outside
   the physical range of the instrument (guitar E2..E6, bass E1..C4, piano A0..C8) is a
   harmonic the model took for a fundamental, dropped with ``out_of_range`` before it
   can vote in a merge or a median;
2. **MERGE** (melodic) — velocity first, gap second, chords decided as a body;
3. **MIN_GAP + MOTOR** (every stem) — a hard merge: anything still closer than
   1/32, *and* anything repeating one pitch faster than a hand can
   (``motor_floor_s`` = 125 ms = 8 attacks a second), whatever the velocities say;
4. **KEY FILTER** (opt-in) — drop notes outside the key of ``meta.json``, in the
   ``safe`` or ``strict`` way; it runs here because "shorter than a sixteenth" has
   to be measured before MIN_DUR stretches every note to the unit;
5. **DEBRIS** (melodic) — a blip that is short *and* quiet is deleted before the
   legato pass could hold it until the next real attack;
6. **LEGATO** (melodic) — carry a clipped tail to the next attack of its stem;
7. **MIN_DUR** (melodic) — lengthen what is still short after that;
8. **ALIGN** (every stem) — bring the stems to one offset;
9. **QUANTIZE** (every melodic stem, and the kit by ``--quantize-percussion``) —
   snap attacks to 1/16 within 30 % of a step.  On the kit the default is
   ``kick_snare``: the bass drum and the snare state the beat and belong on the
   grid, while hats and cymbals *play around* it — that 5–30 ms is the groove, and
   snapping the whole kit (``all``) is what moved 280 of 326 hits on the test
   recording and left a straight pattern where the player had a feel.  ``off``
   leaves the kit entirely alone.
9. **LEGATO-TOUCH** (melodic) — whatever the grid move left half-open is closed;
10. **DROP-SHORT** (melodic, ``--drop-short``, ``safe`` by default) — the last word, on
    the text every other rule has already repaired: a melodic note still shorter than
    half a unit (``safe``) or a whole unit (``strict``) was not saved by the gluing,
    the legato or the stretch, and it is a click rather than a note, so it is deleted.
    The kit is never touched (a hit is short by nature), and neither is a note of a
    tremolo run or a voice of a chord — those are techniques and bodies, not debris;
11. **SPLIT** (opt-in, ``--split-basis weights`` or the legacy ``--split-duration``)
   — the *last* step: a dense melodic stem is divided into 1–3 tracks.  The default
   weighted base scores every note by seven features (duration, top voice of its
   stack, overlap polyphony with a four-voice cap, harmonic attack proximity,
   velocity, register, metrical position), weights the axes, clusters the vectors
   with a deterministic k-means and names the clusters from their centroids
   (``.pad``, ``.chords``, ``.lead``); the legacy base divides by note length into
   ``<stem>.acc``/``.lead``.  The weighted features are measured on the **raw** notes
   (:class:`RawFeatureIndex`, built before MERGE), not on the cleaned text: a legato
   tail or a play-speed stretch says how long a note is *heard*, not how many voices
   sounded, and read on the stretched lengths a single line looked like a
   thirteen-voice chord (a hand takes four).  The legacy base still runs here, on the
   duration the owner will hear, because it is a length rule and nothing else; the
   notes themselves are only renamed, never moved, so ``off`` puts the tracks back
   together.  A chord — notes attacking within ±15 ms — is decided as a body by the
   *median* duration of its notes in the legacy base, otherwise a strum with a held
   top voice would come back as two attacks in two tracks; the weighted base needs no
   such rule because overlap polyphony already reads the chord as a body.
12. **SPLIT BY THE VERTICAL** (one policy row: the guitar of ``--preset two``) — the
   two players of one source are told apart by *simultaneity*, not by length: a note
   that sounds together with another note of the stem and lasts about as long (an
   overlap of the sounding intervals plus lengths within ±35 %) is a chord tone of the
   rhythm guitar (``.rhythm``), a note that sounds alone is a melody note of the lead
   (``.lead``).  The decision is smoothed over ±0.75 s by how many attacks of the window
   sound *together* with another note, so a passing tone between two chords stays with
   the accompaniment, and the one per-note exception is the long top voice of a stack.
   Nothing is deleted or moved; a stem that turns out to hold one player is left whole
   and the ``guitar_split`` block says which half is missing.

The motor ceiling is the one rule the owner stated as absolute: an amateur cannot
"jump like a grasshopper" on one key, so two attacks of one pitch less than 125 ms
apart are one press even when their velocities are 40 apart.  The only exception is
a **tremolo** — a series of three or more repeats with equal steps (within ±10 ms),
which is a technique, not an artefact.

Nothing is BPM-dependent by accident: the unit is ``beat / 4`` (170 ms at 88 BPM),
and ``merge_window``, ``min_gap``, ``min_duration`` and the legato tail are all
shares of it, clamped so a very slow or very fast song still gets playable numbers.
The velocity thresholds and the motor ceiling are not tempo-scaled — a strike is a
strike at any tempo and a hand is a hand.

On top of the tempo there is the **profile of the hands** (``--play-speed``): a
multiplier ``k`` of 1.25 (``slow``), 1.0 (``normal``) or 0.8 (``fast``), or a raw
number such as 1.15 for fine tuning.  It scales the four windows a hand decides —
the merge gap, the minimum note, the legato trigger and the legato tail — and leaves
``min_gap`` and the motor ceiling alone, because those two are the body and not the
tempo.  The multiplier is applied inside the clamps, so a profile moves the numbers
by a few milliseconds and never switches a rule on or off.

Two of the rules also have a **soft** form, so that they never cut by a step:
MIN_DUR leaves a short note as played when the next attack of its stem is closer
than the minimum (a fast passage has no room to be held, and smearing it is exactly
what the owner hears as "не живая игра"), and DEBRIS in a part that attacks faster
than 8 times a second deletes only a quiet note that a louder one buries within
±30 ms — a note swallowed by a chord, not the quiet end of a run.

Deletion comes after the merges on purpose: a 40 ms fragment that merges with its
neighbour becomes a 240 ms note and must not be thrown away before it gets the
chance.  ALIGN measures the attacks that are actually exported, and QUANTIZE is the
last thing allowed to move an attack — which is why the touch-up pass comes after
it: a grid move of a few milliseconds must not re-open a joint the legato pass had
closed.  The short-note sweep is last of all, in front of the split: it is the only
rule that answers "and what is still short after everything was tried", so it cannot
run earlier without throwing away a note that a later rule would have saved.

Nothing is deleted silently: a note that loses its identity to a merge becomes
``rejected`` with reason ``merged:<pitch>``, a blip below the song's 20th velocity
percentile becomes ``rejected`` with ``short_quiet``, a note the key filter dropped
becomes ``rejected`` with ``out_of_key``, a note the register filter found impossible
on the instrument becomes ``rejected`` with ``out_of_range``, and a note the
short-note sweep dropped becomes ``rejected`` with ``drop_short``.  All of them stay in
the list, and every filtered note is listed by pitch and time in ``humanize.json``, so
the sidecar keeps the evidence and the owner can put a single note back by hand.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any, Final

from .config import (
    DEFAULT_BPM,
    DROP_SHORT_MODES,
    QUANTIZE_PERCUSSION_MODES,
    GuitarSplitSettings,
    HumanizeSettings,
    Settings,
    StemPolicySettings,
    StemResolution,
    preset_block,
)
from .melodic import pitch_name
from .rhythm import KEY_NAMES, AnalysisResult, KeyEstimate
from .transcription import NoteEvent
from .velocity import PERCUSSION_STEMS

#: Reject reason of a fragment that was folded into the note before it.
REASON_MERGED: Final[str] = "merged"

#: Reject reason of a note too short to be playing and too quiet to matter.
REASON_SHORT_QUIET: Final[str] = "short_quiet"

#: Reject reason of a note outside the key, dropped by the key filter.
REASON_OUT_OF_KEY: Final[str] = "out_of_key"
#: нота в полутоне внутри длинной: качание вибрато, а не второй удар.
REASON_VIBRATO: Final[str] = "vibrato_splinter"

#: Reject reason of a melodic note still shorter than the sweep's threshold after every
#: other rule had its chance to save it (``--drop-short``).
REASON_DROP_SHORT: Final[str] = "drop_short"

#: Reject reason of a note outside the physical register of its instrument: a
#: harmonic the transcriber took for a fundamental (E7 on a guitar is 2637 Hz, which
#: no guitar can play), dropped before anything else touches the note.
REASON_OUT_OF_RANGE: Final[str] = "out_of_range"

#: Suffix of the accompaniment track a dense melodic stem is split into
#: (``--split-duration``): notes at least a threshold long — chords, a pad, a held
#: underlay.
SPLIT_SUFFIX_ACC: Final[str] = ".acc"

#: Suffix of the melody track of the same split: notes shorter than the threshold —
#: the solo line, a counter-melody, a fill.
SPLIT_SUFFIX_LEAD: Final[str] = ".lead"

#: Suffix of the **pad** track of ``--split-basis weights``: the long, usually
#: polyphonic layer — a held chord, a pad, an underlay.  Names are read from the
#: cluster centroids, not from a rank, so a run that finds no pad simply has no
#: ``.pad`` track.
SPLIT_KIND_PAD: Final[str] = ".pad"

#: Suffix of the **chords** track: polyphonic but not long — a comped chord figure.
SPLIT_KIND_CHORDS: Final[str] = ".chords"

#: Suffix of the **long** half of ``--split-basis median``: every note at least the
#: stem's own median duration.  Two tracks and no model — the owner's "одна
#: строжайшая и длинные ноты" — so the names say only what the rule measured.
SPLIT_SUFFIX_LONG: Final[str] = ".long"

#: Suffix of the **short** half of the same split: every note under the median.
SPLIT_SUFFIX_SHORT: Final[str] = ".short"

#: Suffix of the **rhythm** half of the vertical split of a guitar stem: every note
#: that sounds together with another note of the same stem — a chord tone, a strum,
#: a muted scratch (:func:`split_by_simultaneity`, ``--preset two``).
SPLIT_SUFFIX_RHYTHM: Final[str] = ".rhythm"

#: Intervals of a major scale plus the blue notes (b3, b5, b7).  The owner plays
#: blues and passing tones on purpose; a filter that calls them mistakes would
#: delete music, so they are part of the scale for ``safe``.
MAJOR_SCALE: Final[tuple[int, ...]] = (0, 2, 3, 4, 5, 6, 7, 9, 10, 11)

#: Natural minor plus the dorian sixth — the same courtesy for a minor key.
MINOR_SCALE: Final[tuple[int, ...]] = (0, 2, 3, 5, 7, 8, 9, 10)

#: Window of the "one press, not three" metric written into the sidecar: a pair of
#: same-pitch notes with a *silent* gap under this is heard as one ragged attack.
PAIR_WINDOW_S: Final[float] = 0.080

#: A gap smaller than this is a joint, not a silence: the legato pass deliberately
#: leaves the two notes touching (the line continues), and that is not a tear.
TOUCH_EPS_S: Final[float] = 1e-4

#: Tolerance of every "shorter than" comparison, in seconds.  A duration that is
#: exactly one unit long comes out of the arithmetic as 0.16999999999999993 and must
#: not be counted as "shorter than the unit" by the acceptance metric.
DURATION_EPS_S: Final[float] = 1e-6

#: Tolerance of "the attack did not move", in seconds.  A grid move under a
#: nanosecond is arithmetic noise, not a decision: the percussion report must not
#: count it as a snapped hit.
QUANTIZE_EPS_S: Final[float] = 1e-9

#: Beats of extra grid generated before and after the tracked ones, so that a
#: pickup before the first beat and a note after the last one still snap.
GRID_EXTENSION_BEATS: Final[int] = 4

#: A stem whose median stays this far from the reference after the shift has no
#: single latency to compensate (its onsets are spread over the whole subdivision):
#: the sidecar says so instead of pretending the alignment worked.
ALIGN_WARN_RESIDUAL_S: Final[float] = 0.005

#: GM notes of the bass drum and the snare: 35 acoustic bass drum, 36 bass drum 1,
#: 38 acoustic snare, 40 electric snare.  These two pieces *state* the beat, so a
#: few milliseconds of model latency on them is heard as the band dragging.
GM_KICK_SNARE_NOTES: Final[frozenset[int]] = frozenset({35, 36, 38, 40})

#: GM notes of hats and cymbals: 42 closed hat, 44 pedal hat, 46 open hat, 49 crash,
#: 51 ride, 53 ride bell, 55 splash, 57 crash 2, 59 ride 2.  A hat or a cymbal plays
#: *around* the beat — that 5–30 ms is the groove — so snapping them to the
#: sixteenth turns a shuffle into a straight eighths exercise.  The owner asked for
#: exactly this split: "бочку и снейр квантовать можно, хэты и тарелки несут грув".
GM_HIHAT_CYMBAL_NOTES: Final[frozenset[int]] = frozenset(
    {42, 44, 46, 49, 51, 53, 55, 57, 59}
)


# --- thresholds -----------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Thresholds:
    """The tempo-derived numbers of one run; written into ``humanize.json``.

    The durations are already multiplied by the profile of the hands
    (``play_speed_k``): what is stored here is the number the stage actually uses,
    and the two physical constants (``motor_floor_s``, ``min_gap_s``) stay as they
    are whatever the profile.
    """

    bpm: float
    beat_s: float
    unit_s: float
    merge_gap_s: float
    min_duration_s: float
    min_gap_s: float
    merge_hard_gap_s: float
    merge_velocity_soft: int
    merge_velocity_hard: int
    chord_window_s: float
    motor_floor_s: float
    tremolo_series: int
    tremolo_step_tolerance_s: float
    legato_tail_s: float
    legato_trigger_s: float
    quantize_step_s: float | None
    quantize_shift_s: float
    #: ``--drop-short`` threshold: a melodic note shorter than this is debris by the
    #: time the sweep runs (``None`` in ``off``).
    drop_short_s: float | None = None
    #: name of the ``--play-speed`` profile the run used (``custom`` for a number).
    play_speed: str = "normal"
    #: multiplier that profile applied to the tempo-dependent windows.
    play_speed_k: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary in milliseconds, for the sidecar."""
        return {
            "play_speed": self.play_speed,
            "play_speed_k": round(self.play_speed_k, 3),
            "bpm": round(self.bpm, 3),
            "beat_ms": round(self.beat_s * 1000.0, 1),
            "unit_ms": round(self.unit_s * 1000.0, 1),
            "merge_gap_ms": round(self.merge_gap_s * 1000.0, 1),
            "merge_hard_gap_ms": round(self.merge_hard_gap_s * 1000.0, 1),
            "merge_velocity_soft": self.merge_velocity_soft,
            "merge_velocity_hard": self.merge_velocity_hard,
            "chord_window_ms": round(self.chord_window_s * 1000.0, 1),
            "motor_floor_ms": round(self.motor_floor_s * 1000.0, 1),
            "tremolo_series": self.tremolo_series,
            "tremolo_tolerance_ms": round(self.tremolo_step_tolerance_s * 1000.0, 1),
            "min_gap_ms": round(self.min_gap_s * 1000.0, 1),
            "min_duration_ms": round(self.min_duration_s * 1000.0, 1),
            "legato_tail_ms": round(self.legato_tail_s * 1000.0, 1),
            "legato_trigger_ms": round(self.legato_trigger_s * 1000.0, 1),
            "quantize_step_ms": (
                None if self.quantize_step_s is None else round(self.quantize_step_s * 1000.0, 1)
            ),
            "quantize_max_shift_ms": round(self.quantize_shift_s * 1000.0, 1),
            "drop_short_ms": (
                None if self.drop_short_s is None else round(self.drop_short_s * 1000.0, 1)
            ),
        }


def thresholds_for(
    bpm: float,
    settings: Settings | HumanizeSettings | None = None,
    *,
    quantize: str | None = None,
    drop_short: str | None = None,
) -> Thresholds:
    """Resolve the milliseconds every rule of this stage uses at ``bpm``.

    Nothing downstream hard-codes a duration: at 88 BPM a sixteenth (the unit) is
    170 ms, so the merge window is 85, the floor 45 and the minimum note 170; at
    55 BPM the same unit is 273 ms and the caps are what keep the rules from
    swallowing real repeated notes.  The velocity thresholds and the motor ceiling
    are *not* tempo-scaled — a strike is a strike and a hand is a hand.

    The four windows that describe a hand rather than a bar (merge gap, minimum
    note, legato trigger, legato tail) are then multiplied by the profile of the
    hands, ``play_speed_k``: 1.25 for ``slow``, 1.0 for ``normal``, 0.8 for ``fast``.
    ``min_gap`` and the motor ceiling stay put, and so does the quantisation grid:
    a profile changes the fingers, not the beat.

    A missing tempo falls back to :data:`sunomidi_stemscribe.config.DEFAULT_BPM` instead of
    failing: a run without analysis still gets a usable note text.
    """
    config = _humanize_settings(settings)
    tempo = float(bpm) if bpm and bpm > 0 else DEFAULT_BPM
    step = config.quantize_step_s(tempo, quantize)
    return Thresholds(
        bpm=tempo,
        beat_s=config.beat_s(tempo),
        unit_s=config.unit_s(tempo),
        merge_gap_s=config.merge_gap_s(tempo),
        min_duration_s=config.min_duration_s(tempo),
        min_gap_s=config.min_gap_s(tempo),
        merge_hard_gap_s=config.merge_hard_gap_s,
        merge_velocity_soft=config.merge_velocity_soft,
        merge_velocity_hard=config.merge_velocity_hard,
        chord_window_s=config.chord_window_s,
        motor_floor_s=config.motor_floor_s,
        tremolo_series=config.tremolo_series,
        tremolo_step_tolerance_s=config.tremolo_step_tolerance_s,
        legato_tail_s=config.legato_tail_s(tempo),
        legato_trigger_s=config.legato_trigger_s(tempo),
        quantize_step_s=step,
        quantize_shift_s=config.quantize_max_share * step if step is not None else 0.0,
        drop_short_s=config.drop_short_threshold_s(tempo, drop_short),
        play_speed=config.play_speed_name(),
        play_speed_k=config.play_speed_k(),
    )


# --- grid -----------------------------------------------------------------------


def grid_times(
    beats: Sequence[float],
    per_beat: int = 4,
    *,
    extension_beats: int = GRID_EXTENSION_BEATS,
    beat_period: float | None = None,
) -> list[float]:
    """Grid positions in seconds, ``per_beat`` points for every tracked beat.

    The grid follows the *tracked* beat positions, not one BPM: ``beat_this``
    reports each beat, and subdividing every beat pair separately keeps a slow
    drift under half a subdivision.  The period used to extend the grid before the
    first beat and after the last one is the median inter-beat interval (or
    ``beat_period`` when the caller already knows it).
    """
    positions = sorted(float(value) for value in beats)
    if not positions:
        return []
    period = beat_period if beat_period and beat_period > 0.0 else None
    if period is None:
        gaps = [
            second - first
            for first, second in zip(positions, positions[1:])
            if second > first
        ]
        period = median(gaps) if gaps else 0.0
    if period <= 0.0 or per_beat < 1:
        return list(positions)

    points: list[float] = []
    if len(positions) >= 2:
        for first, second in zip(positions, positions[1:]):
            step = (second - first) / per_beat
            points.extend(first + index * step for index in range(per_beat))
    points.append(positions[-1])

    step = period / per_beat
    head = [positions[0] - index * step for index in range(extension_beats * per_beat, 0, -1)]
    tail = [positions[-1] + index * step for index in range(1, extension_beats * per_beat + 1)]
    return head + points + tail


def nearest_grid(time_s: float, grid: Sequence[float]) -> float | None:
    """Closest grid position to ``time_s``; ``None`` for an empty grid."""
    if not grid:
        return None
    index = bisect_left(grid, time_s)
    candidates = grid[max(0, index - 1) : index + 2]
    return min(candidates, key=lambda position: abs(position - time_s))


def median_offset(
    notes: Sequence[NoteEvent], grid: Sequence[float], *, shift: float = 0.0
) -> float | None:
    """Median signed distance from the attacks in ``notes`` to ``grid``, in seconds.

    Positive means the stem plays late.  The median, not the mean: a handful of
    grace notes and one badly tracked bar must not move the answer.

    ``shift`` measures the notes as if they had already been moved by that amount,
    without touching them — :func:`align_stems` uses it to check a candidate shift
    before applying it.  The offset is a sawtooth (it wraps by one grid step at the
    halfway point), so a shift is *not* guaranteed to move the median by the same
    amount; that is exactly why the shift is verified instead of trusted.
    """
    if not grid:
        return None
    offsets = []
    for note in notes:
        if note.rejected:
            continue
        start = note.start + shift
        position = nearest_grid(start, grid)
        if position is not None:
            offsets.append(start - position)
    if not offsets:
        return None
    return float(median(offsets))


def measure_stem_offsets(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
) -> dict[str, float | None]:
    """Median offset per stem, for every stem that still has accepted notes."""
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            grouped.setdefault(note.stem or "track", []).append(note)
    return {stem: median_offset(group, grid) for stem, group in sorted(grouped.items())}


def count_close_pairs(notes: Sequence[NoteEvent], window_s: float = PAIR_WINDOW_S) -> int:
    """Same-pitch pairs whose *silence* is shorter than ``window_s``.

    This is the metric behind "three presses instead of one": two notes of one
    pitch separated by 0–80 ms of silence are heard as one ragged attack.  The
    count is taken over accepted notes, so it can be compared before and after the
    stage (fragments folded away stay in the list as ``rejected`` on purpose).

    A gap of zero is a **joint, not a silence**: the legato pass deliberately
    carries a tail up to the next attack so the line continues, and two touching
    notes are exactly what a legato is.  Only a hole counts — that is why the
    lower bound is :data:`TOUCH_EPS_S` and not zero.
    """
    by_key: dict[tuple[str, int], list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            by_key.setdefault((note.stem, note.pitch), []).append(note)
    pairs = 0
    for group in by_key.values():
        group.sort(key=lambda item: item.start)
        for first, second in zip(group, group[1:]):
            gap = second.start - first.end
            if TOUCH_EPS_S < gap < window_s:
                pairs += 1
    return pairs


def count_short_notes(notes: Sequence[NoteEvent], unit_s: float) -> tuple[int, int]:
    """``(shorter than the unit, total)`` over the accepted notes of a stem group."""
    accepted = [note for note in notes if not note.rejected]
    short = sum(1 for note in accepted if note.duration < unit_s - DURATION_EPS_S)
    return (short, len(accepted))


# --- merge ----------------------------------------------------------------------


@dataclass(slots=True)
class MergeCounts:
    """How the merge pass decided, per stem — the owner's three numbers."""

    #: notes folded away because their velocities said "same press".
    merged_velocity: dict[str, int] = field(default_factory=dict)
    #: notes folded away because the gap said so (velocities inconclusive).
    merged_gap: dict[str, int] = field(default_factory=dict)
    #: notes folded away by the motor ceiling: one pitch, faster than a hand.
    merged_motor: dict[str, int] = field(default_factory=dict)
    #: pairs kept as two attacks because their velocities said "played twice".
    kept_repeat: dict[str, int] = field(default_factory=dict)
    #: pairs kept because the gap was already wider than the merge window.
    kept_gap: dict[str, int] = field(default_factory=dict)
    #: pairs kept although inside the motor ceiling, because they are a tremolo.
    kept_tremolo: dict[str, int] = field(default_factory=dict)
    #: repetitions pushed apart so that they no longer read as a double trigger.
    gap_normalized: dict[str, int] = field(default_factory=dict)

    def merged(self) -> dict[str, int]:
        """Notes absorbed per stem, whatever the reason."""
        return _add_counts(_add_counts(self.merged_velocity, self.merged_gap), self.merged_motor)

    def totals(self) -> dict[str, int]:
        """Song-wide counters, for ``humanize.json`` and the CLI."""
        return {
            "merged_velocity": sum(self.merged_velocity.values()),
            "merged_gap": sum(self.merged_gap.values()),
            "merged_motor": sum(self.merged_motor.values()),
            "kept_repeat": sum(self.kept_repeat.values()),
            "kept_gap": sum(self.kept_gap.values()),
            "kept_tremolo": sum(self.kept_tremolo.values()),
            "gap_normalized": sum(self.gap_normalized.values()),
        }


@dataclass(slots=True)
class _Chord:
    """Notes sharing one attack, treated as a body by the merge rules."""

    notes: list[NoteEvent]

    @property
    def start(self) -> float:
        """First attack among the still-accepted notes."""
        return min(note.start for note in self._alive)

    @property
    def end(self) -> float:
        """Latest release among the still-accepted notes."""
        return max(note.end for note in self._alive)

    @property
    def _alive(self) -> list[NoteEvent]:
        return [note for note in self.notes if not note.rejected]


def chords_of(notes: Sequence[NoteEvent], window_s: float = 0.015) -> list[_Chord]:
    """Cluster the accepted notes of one stem into chords by attack time.

    Two notes belong to one chord when their attacks are within ``window_s`` of
    the first attack of that chord (the owner's ±15 ms), which is the width of a
    strum or a rolled chord, not of a played rhythm.
    """
    chords: list[_Chord] = []
    current: list[NoteEvent] = []
    anchor = 0.0
    for note in sorted((item for item in notes if not item.rejected), key=lambda item: item.start):
        if not current or note.start - anchor <= window_s:
            if not current:
                anchor = note.start
            current.append(note)
        else:
            chords.append(_Chord(current))
            current = [note]
            anchor = note.start
    if current:
        chords.append(_Chord(current))
    return chords


def tremolo_mask(
    sequence: Sequence[NoteEvent],
    *,
    series: int = 3,
    tolerance_s: float = 0.010,
) -> list[bool]:
    """Mark the notes that belong to an evenly spaced run of ``series``+ repeats.

    A tremolo is a technique: three or more strikes with the *same* step (within
    ``tolerance_s``).  It is the one thing the motor ceiling must not touch — an
    amateur can deliberately shake a key faster than they can play a rhythm, and
    folding that into one long note would erase the effect the player intended.

    The step is measured attack to attack, and the run is marked whole, so both
    pairs inside a run of four are protected, not only the middle one.
    """
    marked = [False] * len(sequence)
    if series < 3 or len(sequence) < series:
        return marked
    steps = [sequence[index + 1].start - sequence[index].start for index in range(len(sequence) - 1)]
    run = 1
    for index in range(1, len(steps)):
        run = run + 1 if abs(steps[index] - steps[index - 1]) <= tolerance_s else 1
        if run >= series - 1:
            for hit in range(index - run, index + 2):
                if 0 <= hit < len(marked):
                    marked[hit] = True
    return marked


def merge_fragments(
    notes: Sequence[NoteEvent],
    *,
    gap_s: float,
    min_gap_s: float = 0.0,
    max_gap_s: float | None = None,
    velocity_soft: int | None = None,
    velocity_hard: int | None = None,
    chord_window_s: float = 0.015,
    motor_floor_s: float = 0.0,
    tremolo_series: int = 3,
    tremolo_tolerance_s: float = 0.010,
    stems: Sequence[str] | None = None,
    reason: str = REASON_MERGED,
    features: "RawFeatureIndex | None" = None,
) -> MergeCounts:
    """Fold torn fragments of one press into one note, decision by decision.

    The **motor ceiling** comes first and overrides everything: a hand strikes one
    key at most eight times a second, so two attacks of one pitch less than
    ``motor_floor_s`` apart are one press even when their velocities are 40 apart
    and even when the model clearly "heard" two onsets — an amateur cannot jump
    like a grasshopper.  A tremolo (an evenly spaced run of ``tremolo_series``
    repeats) is exempt, because there the speed is the point.

    Over that floor two neighbouring notes of the same pitch are one press when
    their velocities are within ``velocity_soft`` (the model cut one attack in
    pieces; a player does not hit twice at the same strength), two attacks when
    their velocities are at least ``velocity_hard`` apart, and in between the gap
    decides: below ``gap_s`` it is one press, above it two.

    Chords are decided as a body: the median velocity difference over the matching
    pitches picks the rule for the whole chord, so a three-note chord is not torn
    apart because one of its notes was re-struck.  A note whose own difference
    contradicts the majority stays on its own — the owner's "действуй по
    большинству, а несовпавшие оставляй отдельными".

    Pairs are taken pitch by pitch, in order, so a chain of three fragments of one
    press keeps being compared against the note that absorbed its predecessors.  A
    pair kept as a real repetition is pushed apart to at least ``min_gap_s``, so two
    genuine attacks 15 ms apart do not read as a flam the model invented.

    ``velocity_soft=None`` disables the velocity rules and makes the function a
    pure gap merge; that is how :func:`humanize` runs the MIN_GAP safety net.

    ``features`` is the :class:`RawFeatureIndex` the weighted split will read: every
    fold is recorded there, so a press built from three fragments is clustered by the
    features of its longest fragment instead of losing them.

    Returns :class:`MergeCounts` with the counters the sidecar reports.
    """
    counts = MergeCounts()
    pure_gap = velocity_soft is None or velocity_hard is None
    window = max_gap_s if max_gap_s is not None else (gap_s if pure_gap else max(gap_s, 0.120))

    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    for stem, group in grouped.items():
        chords = chords_of(group, chord_window_s)
        chord_of = {id(note): chord for chord in chords for note in chord.notes}
        # Chord verdicts are measured before anything moves: a chord is decided as a
        # body, and re-reading its velocities after half of it has been folded into
        # the previous chord would let the order of the loop decide the music.
        verdicts: dict[tuple[int, int], float] = {}
        if not pure_gap:
            for index, first in enumerate(chords):
                for second in chords[index + 1 :]:
                    if second.start - first.end >= window:
                        break
                    pairs = _matching_pairs(first, second)
                    if pairs:
                        verdicts[(id(first), id(second))] = float(
                            median(abs(a.velocity - b.velocity) for a, b in pairs)
                        )
        by_pitch: dict[int, list[NoteEvent]] = {}
        for note in sorted((item for item in group if not item.rejected), key=lambda item: item.start):
            by_pitch.setdefault(note.pitch, []).append(note)

        for pitch, sequence in sorted(by_pitch.items()):
            protected = tremolo_mask(
                sequence, series=tremolo_series, tolerance_s=tremolo_tolerance_s
            )
            kept: NoteEvent | None = None
            previous = -1
            for index, note in enumerate(sequence):
                if kept is None:
                    kept, previous = note, index
                    continue
                attack = note.start - kept.start
                if (
                    motor_floor_s > 0.0
                    and attack < motor_floor_s
                    and not (protected[index] and protected[previous])
                ):
                    _fold(kept, note, reason, counts.merged_motor, stem, features)
                    continue
                if motor_floor_s > 0.0 and attack < motor_floor_s:
                    counts.kept_tremolo[stem] = counts.kept_tremolo.get(stem, 0) + 1
                gap = note.start - kept.end
                if gap >= window:
                    kept, previous = note, index
                    continue
                if pure_gap:
                    if gap < gap_s:
                        _fold(kept, note, reason, counts.merged_gap, stem, features)
                    else:
                        counts.kept_gap[stem] = counts.kept_gap.get(stem, 0) + 1
                        kept, previous = note, index
                    continue

                difference = abs(kept.velocity - note.velocity)
                verdict = _chord_difference(chord_of, verdicts, kept, note, difference)
                if verdict <= velocity_soft:
                    merge = difference < velocity_hard      # the majority decides
                    by_velocity = True
                elif verdict >= velocity_hard:
                    merge = False
                    by_velocity = True
                else:
                    merge = gap < gap_s
                    by_velocity = False

                if merge:
                    bucket = counts.merged_velocity if by_velocity else counts.merged_gap
                    _fold(kept, note, reason, bucket, stem, features)
                    continue

                if by_velocity:
                    counts.kept_repeat[stem] = counts.kept_repeat.get(stem, 0) + 1
                    _ensure_gap(kept, note, min_gap_s, counts.gap_normalized, stem)
                else:
                    counts.kept_gap[stem] = counts.kept_gap.get(stem, 0) + 1
                kept, previous = note, index
    return counts


def _chord_difference(
    chord_of: dict[int, _Chord],
    verdicts: dict[tuple[int, int], float],
    left: NoteEvent,
    right: NoteEvent,
    own_difference: int,
) -> float:
    """Velocity difference that decides a pair: the chord median when it has one.

    The owner's rule for chords is that the chord is decided as a body, so a pair
    that belongs to two different chords is judged by the median difference over
    all their matching pitches, measured once, before any note moved.  A pair
    inside one chord (a duplicate detection at the same attack) has no body to
    consult and is judged by its own velocities.
    """
    first = chord_of.get(id(left))
    second = chord_of.get(id(right))
    if first is None or second is None or first is second:
        return float(own_difference)
    return verdicts.get((id(first), id(second)), float(own_difference))


def _matching_pairs(current: _Chord, following: _Chord) -> list[tuple[NoteEvent, NoteEvent]]:
    """Same-pitch ``(earlier, later)`` pairs between two neighbouring chords."""
    left: dict[int, list[NoteEvent]] = {}
    right: dict[int, list[NoteEvent]] = {}
    for note in current._alive:
        left.setdefault(note.pitch, []).append(note)
    for note in following._alive:
        right.setdefault(note.pitch, []).append(note)
    pairs: list[tuple[NoteEvent, NoteEvent]] = []
    for pitch in sorted(set(left) & set(right)):
        first = sorted(left[pitch], key=lambda item: item.start)
        second = sorted(right[pitch], key=lambda item: item.start)
        pairs.extend(zip(first, second))
    return pairs


def _fold(
    left: NoteEvent,
    right: NoteEvent,
    reason: str,
    bucket: dict[str, int],
    stem: str,
    features: "RawFeatureIndex | None" = None,
) -> None:
    """Fold ``right`` into ``left``: one press, held, with the louder attack."""
    left.end = max(left.end, right.end)
    if right.velocity > left.velocity:
        left.velocity = right.velocity
    left.confidence = max(left.confidence, right.confidence)
    left.flags = tuple(dict.fromkeys((*left.flags, *right.flags)))
    if features is not None:
        # The split's features were measured on the raw text; one press that absorbed
        # a fragment must answer as one note, so the merge group is recorded here.
        features.merge(left, right)
    _drop(right, f"{reason}:{left.pitch}")
    bucket[stem] = bucket.get(stem, 0) + 1


def _ensure_gap(
    left: NoteEvent,
    right: NoteEvent,
    min_gap_s: float,
    bucket: dict[str, int],
    stem: str,
) -> None:
    """Push a genuine second attack far enough from the first not to be a flam."""
    if min_gap_s <= 0.0:
        return
    gap = right.start - left.end
    if gap >= min_gap_s:
        return
    # A tenth of a millisecond of slack: the MIN_GAP pass that follows merges
    # anything strictly closer than ``min_gap_s``, and floating point must not hand
    # it the pair this rule just decided to keep.
    shift = min_gap_s - gap + 1e-4
    right.start += shift
    right.end += shift
    bucket[stem] = bucket.get(stem, 0) + 1


# --- key filter -----------------------------------------------------------------


def key_scale_pitch_classes(tonic: str, mode: str = "major") -> frozenset[int]:
    """Pitch classes the key filter lets through, with the colour tones of the mode.

    A major key keeps its blues notes (b3, b5, b7) and a minor key keeps the dorian
    sixth: both are played on purpose, and a filter that treats them as mistakes
    would delete music instead of artefacts.  An unknown tonic or mode gives an empty
    set, which the caller must read as "the scale is not known".
    """
    try:
        root = KEY_NAMES.index(tonic.strip().replace("\u266f", "#"))
    except ValueError:
        return frozenset()
    intervals = MINOR_SCALE if mode.strip().lower() == "minor" else MAJOR_SCALE
    return frozenset((root + interval) % 12 for interval in intervals)


@dataclass(slots=True)
class KeyFilterReport:
    """What the key filter did — written into ``humanize.json`` as ``key_filter``."""

    mode: str = "off"
    #: notes actually tested against the scale (``False`` when the mode or the key
    #: confidence forbade filtering).
    applied: bool = False
    tonic: str | None = None
    key_mode: str | None = None
    confidence: float | None = None
    #: pitch classes the filter allowed, in chroma order.
    scale: list[int] = field(default_factory=list)
    #: every dropped note, so the owner can put one back by hand.
    removed: list[dict[str, Any]] = field(default_factory=list)
    per_stem: dict[str, int] = field(default_factory=dict)
    #: ноты вне лада, которые остались в файле с флагом «проверь ушами».
    flagged: list[dict[str, Any]] = field(default_factory=list)
    per_stem_flagged: dict[str, int] = field(default_factory=dict)
    warning: str | None = None

    @property
    def removed_total(self) -> int:
        """How many notes the filter dropped."""
        return len(self.removed)

    @property
    def flagged_total(self) -> int:
        """Сколько нот вне лада осталось в файле с флагом."""
        return len(self.flagged)

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``key_filter`` block: mode, key, what went, why."""
        return {
            "mode": self.mode,
            "applied": self.applied,
            "tonic": self.tonic,
            "key_mode": self.key_mode,
            "confidence": None if self.confidence is None else round(self.confidence, 3),
            "scale": self.scale,
            "removed_total": len(self.removed),
            "per_stem": dict(self.per_stem),
            "removed": self.removed,
            "flagged_total": len(self.flagged),
            "per_stem_flagged": dict(self.per_stem_flagged),
            "flagged": self.flagged,
            "warning": self.warning,
        }


@dataclass(slots=True)
class VibratoReport:
    """What the vibrato pass removed — written into ``humanize.json``."""

    ratio: float = 2.0
    overlap_share: float = 0.5
    removed: list[dict[str, Any]] = field(default_factory=list)
    per_stem: dict[str, int] = field(default_factory=dict)

    @property
    def removed_total(self) -> int:
        """Сколько нот убрано как осколки вибрато."""
        return len(self.removed)

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``vibrato`` block."""
        return {
            "ratio": self.ratio,
            "overlap_share": self.overlap_share,
            "removed_total": len(self.removed),
            "per_stem": dict(self.per_stem),
            "removed": self.removed,
        }


def drop_vibrato_splinters(
    notes: Sequence[NoteEvent],
    *,
    ratio: float = 2.0,
    overlap_share: float = 0.5,
    max_short_s: float = 0.30,
    min_host_s: float = 0.50,
    min_delay_s: float = 0.10,
    stems: Sequence[str] | None = None,
) -> VibratoReport:
    """Убрать ноту, которая в полутоне от длинной и звучит внутри неё.

    Почему: вибрато на гитаре качается на полтона, и basic-pitch принимает
    верхнюю половину качания за отдельные короткие ноты в полутоне. Владелец
    слышит это как «ноты мимо лада», хотя обе высоты в гамме.  На треке 3:14
    таких осколков 17 из 606 нот, и именно они попадают в спорные места
    (7.48 и 7.68 — три коротких B3 поверх выдержанного A#3).

    Правило: сосед по полутону, у которого длительность минимум в ``ratio``
    раз меньше и который перекрыт длинной нотой минимум на ``overlap_share``
    своей длины, — не вторая нота, а качание первой.
    """
    report = VibratoReport(ratio=ratio, overlap_share=overlap_share)
    alive = [
        note
        for note in notes
        if not note.rejected and (stems is None or note.stem in stems)
    ]
    alive.sort(key=lambda note: (note.start, note.pitch))
    for index, short_note in enumerate(alive):
        if short_note.rejected:
            continue
        span = short_note.end - short_note.start
        if span <= 0.0:
            continue
        for other in alive:
            if other is short_note or other.rejected:
                continue
            if abs(other.pitch - short_note.pitch) != 1:
                continue
            host_span = other.end - other.start
            if host_span < span * ratio:
                continue
            # Осколок вибрато всегда короче четверти и появляется уже ВНУТРИ
            # длинной ноты, а не на её атаке: иначе это аккорд из полутонов,
            # а такое бывает в реальной музыке и трогать его нельзя.
            if span > max_short_s or host_span < min_host_s:
                continue
            if short_note.start - other.start < min_delay_s:
                continue
            overlap = min(other.end, short_note.end) - max(other.start, short_note.start)
            if overlap <= 0.0 or overlap / span < overlap_share:
                continue
            _drop(short_note, REASON_VIBRATO)
            report.removed.append(
                {
                    "stem": short_note.stem,
                    "pitch": short_note.pitch,
                    "start": round(short_note.start, 3),
                    "duration_ms": round(span * 1000.0, 1),
                    "host_pitch": other.pitch,
                    "host_start": round(other.start, 3),
                }
            )
            report.per_stem[short_note.stem] = report.per_stem.get(short_note.stem, 0) + 1
            break
    return report


def filter_by_key(
    notes: Sequence[NoteEvent],
    *,
    mode: str,
    unit_s: float,
    key: KeyEstimate | None,
    confidence_min: float = 0.60,
    long_note_s: float = 0.12,
    stems: Sequence[str] | None = None,
) -> KeyFilterReport:
    """Drop notes outside the key of the song, in the way the owner asked for.

    ``off`` does nothing.  ``strict`` drops every accepted note whose pitch class is
    outside the scale — the answer for a song that stays in one key.  ``safe`` drops
    a note only when it is *both* shorter than the unit and quieter than the median
    velocity of its own stem, i.e. when it looks like an artefact rather than like a
    note somebody played: a blue note or a passing tone is usually either long or
    loud, and survives.

    A key whose confidence is below ``confidence_min`` filters nothing at all, in
    either mode, and says so in the report: a doubtful tonality must not delete
    notes.

    The length test is taken on the note as it stands *now*.  That is why the stage
    runs before MIN_DUR: once every note has been stretched to the unit, "shorter
    than a sixteenth" would never be true and ``safe`` would silently filter nothing.
    """
    report = KeyFilterReport(mode=mode)
    if mode == "off":
        return report
    if key is None:
        report.warning = "тональность неизвестна (анализ не запускался) — фильтр по ладу не применяется"
        return report
    report.tonic = key.tonic
    report.key_mode = key.mode
    report.confidence = float(key.confidence)
    if key.confidence < confidence_min:
        report.warning = (
            f"тональность {key.label()} определена с уверенностью {key.confidence:.2f} "
            f"< {confidence_min:.2f} — фильтр по ладу не применяется"
        )
        return report
    scale = key_scale_pitch_classes(key.tonic, key.mode)
    if not scale:  # pragma: no cover - the analysis always names a known tonic
        report.warning = f"неизвестная тоника {key.tonic!r} — фильтр по ладу не применяется"
        return report
    report.scale = sorted(scale)
    report.applied = True

    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)
    medians = {stem: median([note.velocity for note in group]) for stem, group in grouped.items()}

    for stem, group in sorted(grouped.items()):
        for note in sorted(group, key=lambda item: item.start):
            if note.pitch % 12 in scale:
                continue
            if mode == "smart":
                if note.duration >= long_note_s:
                    # Длинная нота вне лада — педаль, блюзовая нота или верно
                    # сыгранная чужая ступень. Удалять её нельзя, как и молчать о
                    # ней: нота остаётся в файле, а флаг говорит «проверь ушами».
                    _flag(note, "out_of_key")
                    report.flagged.append(
                        {
                            "stem": stem,
                            "pitch": note.pitch,
                            "start": round(note.start, 3),
                            "velocity": note.velocity,
                            "duration_ms": round(note.duration * 1000.0, 1),
                        }
                    )
                    report.per_stem_flagged[stem] = report.per_stem_flagged.get(stem, 0) + 1
                    continue
            elif mode == "safe" and (
                note.duration >= unit_s or note.velocity >= medians[stem]
            ):
                continue
            _drop(note, REASON_OUT_OF_KEY)
            report.removed.append(
                {
                    "stem": stem,
                    "pitch": note.pitch,
                    "start": round(note.start, 3),
                    "velocity": note.velocity,
                    "duration_ms": round(note.duration * 1000.0, 1),
                }
            )
            report.per_stem[stem] = report.per_stem.get(stem, 0) + 1
    return report


# --- the physical register of the instrument -------------------------------------


@dataclass(slots=True)
class PitchRangeReport:
    """What the register filter did — written into ``humanize.json`` as ``pitch_range``."""

    #: whether any stem of the run carried a range at all.
    enabled: bool = False
    #: stem -> ``[low, high]`` in MIDI, or ``None`` for a stem the table leaves open
    #: (``other``: a synth layer can be anything).
    ranges: dict[str, list[int] | None] = field(default_factory=dict)
    #: every dropped note, so the owner can put one back by hand.
    removed: list[dict[str, Any]] = field(default_factory=list)
    per_stem: dict[str, int] = field(default_factory=dict)

    @property
    def removed_total(self) -> int:
        """How many notes the register filter dropped."""
        return len(self.removed)

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``pitch_range`` block: the ranges, what went, why."""
        return {
            "enabled": self.enabled,
            "ranges": dict(self.ranges),
            "removed_total": len(self.removed),
            "per_stem": dict(self.per_stem),
            "removed": self.removed,
        }


def pitch_ranges(
    policies: StemPolicySettings | None, stems: Sequence[str]
) -> dict[str, tuple[int, int] | None]:
    """The register of every stem of a run, read off the policy table.

    A stem the table does not know (``vocals``) and a policy that states no range
    (``other``, the kit) both answer ``None``: nothing is cut, which is the only safe
    default — a wrong range would delete music, a missing one only leaves a harmonic.
    A table switched off (``--stem-policies off``) is no table at all: every stem is
    ``None``, because the register is a row of that table and not a global setting.
    The lookup is :meth:`StemPolicySettings.for_stem`, so a split stem keeps the range
    of the stem it came from (``guitar.lead`` -> ``guitar``).
    """
    if policies is not None and not policies.enabled:
        policies = None
    ranges: dict[str, tuple[int, int] | None] = {}
    for stem in sorted(set(stems)):
        if not stem or stem in PERCUSSION_STEMS:
            continue
        policy = policies.for_stem(stem) if policies is not None else None
        ranges[stem] = None if policy is None else policy.pitch_range
    return ranges


def simultaneity_stems(
    policies: StemPolicySettings | None, stems: Sequence[str]
) -> list[str]:
    """Stems whose policy row divides them by the vertical (the guitar of ``two``).

    A table switched off (``--stem-policies off``) is no table at all: no stem is
    divided, because the split is a row of that table and not a global setting.  The
    kit and a stem another base already divided (``.rhythm``, ``.lead``) are skipped,
    so a second run over the output of the first cannot divide a track twice.  The
    lookup is :meth:`StemPolicySettings.for_stem`, so the halves of a divided stem
    keep the row of the stem they came from.
    """
    if policies is None or not policies.enabled:
        return []
    result: list[str] = []
    for stem in sorted(set(stems)):
        if not stem or stem in PERCUSSION_STEMS or _is_split_track(stem):
            continue
        policy = policies.for_stem(stem)
        if policy is not None and policy.split_simultaneity:
            result.append(stem)
    return result


def filter_by_pitch_range(
    notes: Sequence[NoteEvent],
    ranges: Mapping[str, tuple[int, int] | None],
) -> PitchRangeReport:
    """Drop notes the instrument cannot physically play, before anything else.

    A guitar is an E2..E6 instrument; basic-pitch happily reports F#2..E7 on a guitar
    stem, and 2637 Hz is a harmonic of the string, not a note — the model heard the
    second partial of a high note and called it a fundamental.  The same is true of a
    bass above C4 (a leaking guitar, a fifth harmonic) and of a piano outside A0..C8.
    Those notes are not debris of the *performance*, they are impossible on the
    instrument, so the stage marks them ``rejected`` with ``out_of_range`` and the
    export never sees them; the count and the list land in the ``pitch_range`` block
    of ``humanize.json``.

    Running first is the point: a harmonic must not have voted in MERGE, in the
    velocity median or in the key filter before being cut, and the reasons of the
    sidecar stay honest (``_drop`` keeps the first reason a note got).

    ``ranges`` maps a stem to its ``(low, high)`` in MIDI, or to ``None`` when the
    stem is unbounded (``other``, the kit, a stem the table does not know).  A note of
    an unbounded stem is never touched.
    """
    report = PitchRangeReport(enabled=any(value is not None for value in ranges.values()))
    report.ranges = {
        stem: None if value is None else [int(value[0]), int(value[1])]
        for stem, value in sorted(ranges.items())
    }
    for note in sorted(notes, key=lambda item: (item.stem, item.start, item.pitch)):
        if note.rejected:
            continue
        bounds = ranges.get(note.stem)
        if bounds is None:
            continue
        low, high = bounds
        if low <= note.pitch <= high:
            continue
        _drop(note, REASON_OUT_OF_RANGE)
        report.removed.append(
            {
                "stem": note.stem,
                "pitch": note.pitch,
                "name": pitch_name(note.pitch),
                "start": round(note.start, 3),
                "velocity": note.velocity,
                "duration_ms": round(note.duration * 1000.0, 1),
            }
        )
        report.per_stem[note.stem] = report.per_stem.get(note.stem, 0) + 1
    return report


# --- debris and length ----------------------------------------------------------


def count_short_without_room(
    notes: Sequence[NoteEvent], min_duration_s: float, *, chord_window_s: float = 0.015
) -> int:
    """Notes still shorter than the minimum although the stem left room to hold them.

    This is the *defect* count of MIN_DUR, as opposed to the raw "shorter than a
    sixteenth" count: :func:`enforce_min_duration` deliberately leaves a short note
    alone when the next attack of its stem is closer than the minimum, so on a part
    that plays faster than the sixteenth most notes are short by nature and none of
    them is a mistake.  What is a mistake is a short note with nothing in front of it
    for a whole minimum — there the stage had room and did not use it.
    """
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            grouped.setdefault(note.stem, []).append(note)
    starved = 0
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: item.start)
        starts = [item.start for item in ordered]
        for note in ordered:
            if note.duration >= min_duration_s - DURATION_EPS_S:
                continue
            index = bisect_left(starts, note.start + chord_window_s)
            if index >= len(starts) or starts[index] >= note.start + min_duration_s - DURATION_EPS_S:
                starved += 1
    return starved


def attack_density(notes: Sequence[NoteEvent], window_s: float | None = None) -> float:
    """Attacks per second of a group of notes — how busy that part is.

    Measured between the first and the last *attack*, not over the length of the
    song: a guitar that enters only in the chorus is dense where it plays, and
    averaging its silence in would hide the chord that buries a note.  Fewer than
    two attacks have no rate and return ``0.0``.

    With ``window_s`` the rate is measured **around** each note instead (see
    :func:`_local_density`): a part is dense in the chorus and sparse in the intro,
    and the density rule of :func:`drop_quiet_debris` has to look where the note is.
    """
    starts = sorted(note.start for note in notes if not note.rejected)
    if len(starts) < 2:
        return 0.0
    span = starts[-1] - starts[0]
    return float(len(starts) - 1) / span if span > 0.0 else 0.0


def _local_density(starts: Sequence[float], position: float, window_s: float) -> float:
    """Attacks per second inside ``position ± window_s``, given sorted ``starts``.

    ``window_s`` is the half-width, so the measured stretch is ``2 * window_s`` and
    8 attacks a second means eight attacks in half a second of music.
    """
    low = bisect_left(starts, position - window_s)
    high = bisect_right(starts, position + window_s)
    count = high - low
    if count < 2:
        return 0.0
    return float(count - 1) / (2.0 * window_s)


def _buried(
    note: NoteEvent, group: Sequence[NoteEvent], window_s: float
) -> bool:
    """Whether a louder note attacks within ``window_s`` of ``note``, either side.

    That is what "забита аккордом" means: the note is not a voice of its own but a
    quiet string inside a louder attack, and removing it takes nothing away.  One
    louder neighbour is enough — the bottom note of a strum has nothing before it,
    and it is still part of the chord.
    """
    for other in group:
        if other is note or other.rejected or other.velocity <= note.velocity:
            continue
        if abs(other.start - note.start) <= window_s:
            return True
    return False


def drop_quiet_debris(
    notes: Sequence[NoteEvent],
    *,
    min_duration_s: float,
    quiet_velocity: float,
    stems: Sequence[str] | None = None,
    dense_rate: float = 0.0,
    neighbour_window_s: float = 0.030,
    density_window_s: float = 0.5,
) -> dict[str, int]:
    """Reject notes that are short *and* quiet before the tails are carried.

    A 40 ms blip below the song's 20th velocity percentile is debris in a gap of
    the arrangement.  It has to go before :func:`extend_legato` runs, otherwise the
    legato rule would hold the debris until the next real attack and hand the DAW a
    long quiet note that was never played.  Deletion still happens after the
    merges — a fragment that became part of a normal note is long by now and is not
    debris any more.

    **A dense part keeps its notes.**  When ``dense_rate`` is positive and the stem
    attacks faster than that many times a second *around the note* (within
    ``density_window_s``), being short and quiet is not enough: the note is dropped
    only when a louder note attacks within ``neighbour_window_s`` of it
    (:func:`_buried`), i.e. the quiet note is plainly part of a louder chord.  A
    quiet short note in a fast run is a real note of the run; the owner hears it, and
    mass-deleting the quiet end of a crescendo is the one thing this stage must not
    do.

    Returns ``{stem: deleted}``.
    """
    by_stem: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        by_stem.setdefault(note.stem, []).append(note)

    deleted: dict[str, int] = {}
    for stem, group in sorted(by_stem.items()):
        if stems is not None and stem not in stems:
            continue
        starts = sorted(note.start for note in group)
        doomed = []
        for note in group:
            if note.duration >= min_duration_s or note.velocity >= quiet_velocity:
                continue
            if dense_rate > 0.0:
                dense = _local_density(starts, note.start, density_window_s) > dense_rate
                if dense and not _buried(note, group, neighbour_window_s):
                    continue
            doomed.append(note)
        if not doomed:
            continue
        for note in doomed:
            _drop(note, REASON_SHORT_QUIET)
        deleted[stem] = len(doomed)
    return deleted


def enforce_min_duration(
    notes: Sequence[NoteEvent],
    *,
    min_duration_s: float,
    quiet_velocity: float | None = None,
    stems: Sequence[str] | None = None,
    chord_window_s: float = 0.015,
) -> tuple[dict[str, int], dict[str, int]]:
    """Lengthen notes shorter than ``min_duration_s``; optionally drop the quiet ones.

    Runs *after* the merges and the legato pass, on the text they left behind: a
    40 ms fragment that joined its neighbour is 240 ms long by now and must not be
    deleted before it gets the chance to exist.

    A short note is two different things.  A loud one near the top of the stem is a
    grace note or a pick attack whose tail the model clipped: it is stretched to
    the unit.  A quiet one is debris in a gap of the arrangement, and stretching it
    would invent a note the owner then deletes by hand — :func:`humanize` removes
    those in :func:`drop_quiet_debris` *before* the legato pass, so ``quiet_velocity``
    is left at ``None`` there and the pass only stretches.  The parameter stays for
    callers that want the one-stop behaviour.

    **A fast passage keeps its length.**  The stretch never reaches the next attack
    of the *stem* (any pitch, not just the same one): if the player is already on
    the next note before ``min_duration_s`` has passed, there is no room to hold the
    short one, and the note is left exactly as played instead of smearing a run the
    owner deliberately played fast.  The same guard covers the next attack of the
    same pitch, where an overlap is the one thing the export cannot represent.
    Attacks within ``chord_window_s`` of the note's own start are the same attack (a
    strummed chord) and do not cap it.

    Returns ``({stem: extended}, {stem: deleted})``.
    """
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    extended: dict[str, int] = {}
    deleted: dict[str, int] = {}
    for stem, group in grouped.items():
        ordered = sorted(group, key=lambda item: item.start)
        starts = [item.start for item in ordered]
        for note in ordered:
            if note.duration >= min_duration_s - DURATION_EPS_S:
                continue
            if quiet_velocity is not None and note.velocity < quiet_velocity:
                _drop(note, REASON_SHORT_QUIET)
                deleted[stem] = deleted.get(stem, 0) + 1
                continue
            target = note.start + min_duration_s
            index = bisect_left(starts, note.start + chord_window_s)
            if index < len(starts) and starts[index] < target - DURATION_EPS_S:
                # A fast passage: the next attack of the stem is closer than the
                # minimum, so there is no room to hold this note — leave it the
                # length the player gave it instead of smearing the run.
                continue
            reach = max(target, note.start + 0.001)
            if reach <= note.end + DURATION_EPS_S:
                continue
            note.end = reach
            extended[stem] = extended.get(stem, 0) + 1
    return extended, deleted


# --- legato ---------------------------------------------------------------------


def extend_legato(
    notes: Sequence[NoteEvent],
    *,
    tail_s: float,
    trigger_s: float,
    min_duration_s: float,
    cap_s: float | None = None,
    chord_window_s: float = 0.015,
    stems: Sequence[str] | None = None,
) -> dict[str, int]:
    """Carry a clipped tail up to the next attack of its stem — "не рвано".

    This is the owner's third rule and the one he cares about most: a note must not
    stop in the middle of nothing.  If the model clipped the release — the note is
    shorter than a unit, or less than ``trigger_s`` is left before the next attack
    of the same pitch — the tail is extended to **the next attack of the stem**
    (any pitch: a bass player holds the string until the next finger), so the line
    joins up.  If nothing follows the note at all, it is carried to ``tail_s``
    (0.75 unit) instead of being left as a stub.

    The reference is the next attack of the *stem*, not of the pitch, which is what
    separates "held" from "re-struck": a re-strike has its own attack and the tail
    stops exactly there, while a note with nothing after it in its own voice keeps
    sounding.  Attacks within ``chord_window_s`` of the note's own start are the
    same attack (a strummed chord) and do not count as a following event.

    The carry is capped at ``cap_s`` (one unit) from the note's own start: past that
    it is a pedal, not a finger, and the owner is explicit that a pianist at a slow
    tempo plays *with articulation* — a 135 ms staccato chord must not come back as
    a 680 ms held one just because the next chord is far away.  A hole wider than the
    unit is articulation; a hole narrower than a flam is a tear, and the touch-up
    pass closes it.

    A tail is never shortened and never pushed past the next attack of the same
    pitch — an overlap of one pitch with itself is the one thing the export cannot
    represent.

    Returns ``{stem: notes extended}``.
    """
    extended: dict[str, int] = {}
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    for stem, group in grouped.items():
        ordered = sorted(group, key=lambda item: item.start)
        starts = [item.start for item in ordered]
        by_pitch: dict[int, list[NoteEvent]] = {}
        for note in ordered:
            by_pitch.setdefault(note.pitch, []).append(note)
        following: dict[int, float] = {}
        for sequence in by_pitch.values():
            for first, second in zip(sequence, sequence[1:]):
                following[id(first)] = second.start

        for note in ordered:
            next_same_pitch = following.get(id(note))
            clipped = note.duration < min_duration_s or (
                next_same_pitch is not None and next_same_pitch - note.end < trigger_s
            )
            if not clipped:
                continue
            index = bisect_left(starts, note.start + chord_window_s)
            if index < len(starts):
                target = starts[index]
                if cap_s is not None:
                    target = min(target, note.start + cap_s)
            else:
                target = note.start + tail_s
            if next_same_pitch is not None:
                target = min(target, next_same_pitch)
            target = max(target, note.end)
            if target > note.end + TOUCH_EPS_S:
                note.end = target
                extended[stem] = extended.get(stem, 0) + 1
    return extended


def close_short_gaps(
    notes: Sequence[NoteEvent],
    *,
    window_s: float = PAIR_WINDOW_S,
    tremolo_series: int = 3,
    tremolo_tolerance_s: float = 0.010,
    stems: Sequence[str] | None = None,
) -> dict[str, int]:
    """Join two same-pitch notes that are left with a short hole between them.

    The last thing the stage does, and it exists because of the grid: moving an
    attack by five milliseconds re-opens a joint the legato pass had closed, and a
    40 ms hole between two presses of one pitch is not articulation at 88 BPM — it
    is a cut.  Where such a hole survives, the earlier note is carried to the
    later attack, so the pair becomes one continuous line instead of a tear.

    Percussion is left alone: a hi-hat *is* a short stroke and closing the gap
    between two hits would turn the pattern into a smear.  So is a tremolo — the
    same evenly spaced run the motor ceiling protects, because there the short
    strokes are the effect.

    Returns ``{stem: holes closed}``.
    """
    closed: dict[str, int] = {}
    grouped: dict[tuple[str, int], list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault((note.stem, note.pitch), []).append(note)
    for (stem, _pitch), group in grouped.items():
        group.sort(key=lambda item: item.start)
        protected = tremolo_mask(group, series=tremolo_series, tolerance_s=tremolo_tolerance_s)
        for index, (first, second) in enumerate(zip(group, group[1:])):
            if protected[index] and protected[index + 1]:
                continue
            gap = second.start - first.end
            if TOUCH_EPS_S < gap < window_s:
                first.end = second.start
                closed[stem] = closed.get(stem, 0) + 1
    return closed


# --- drop short -----------------------------------------------------------------


@dataclass(slots=True)
class DropShortReport:
    """What the short-note sweep did — the ``drop_short`` block of ``humanize.json``.

    Three numbers matter to the owner: the mode and the threshold in milliseconds (what
    "short" meant in this run), and how many notes went per stem.  Every deleted note
    is listed by pitch and time so one can be put back by hand, and the two protection
    counters say how many short notes the sweep *kept* because they are a technique
    (a tremolo) or a body (a chord) — evidence that the rule did not just cut by
    duration.
    """

    mode: str = "off"
    #: whether the sweep ran with a threshold at all.
    applied: bool = False
    #: duration a melodic note had to reach to stay, milliseconds.
    threshold_ms: float | None = None
    #: width of the vertical window that makes two attacks one chord, milliseconds.
    chord_window_ms: float | None = None
    #: every dropped note, so the owner can put one back by hand.
    removed: list[dict[str, Any]] = field(default_factory=list)
    #: stem -> notes dropped.
    per_stem: dict[str, int] = field(default_factory=dict)
    #: stem -> short notes kept because they belong to a tremolo run.
    kept_tremolo: dict[str, int] = field(default_factory=dict)
    #: stem -> short notes kept because they are a voice of a chord.
    kept_chord: dict[str, int] = field(default_factory=dict)

    @property
    def removed_total(self) -> int:
        """How many notes the sweep dropped."""
        return len(self.removed)

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``drop_short`` block: mode, threshold, what went, why not."""
        return {
            "mode": self.mode,
            "applied": self.applied,
            "threshold_ms": self.threshold_ms,
            "chord_window_ms": self.chord_window_ms,
            "removed_total": len(self.removed),
            "per_stem": dict(self.per_stem),
            "kept_tremolo": dict(self.kept_tremolo),
            "kept_chord": dict(self.kept_chord),
            "removed": self.removed,
        }


def drop_short_notes(
    notes: Sequence[NoteEvent],
    *,
    mode: str,
    threshold_s: float | None,
    chord_window_s: float = 0.020,
    tremolo_series: int = 3,
    tremolo_tolerance_s: float = 0.010,
    stems: Sequence[str] | None = None,
) -> DropShortReport:
    """Delete melodic notes shorter than ``threshold_s`` — the last word of the stage.

    The sweep runs **after** every rule that can save a note: MERGE has glued the
    fragments, MIN_GAP and the motor ceiling have folded the double triggers, LEGATO
    has carried the clipped tails and MIN_DUR has stretched what it had room to
    stretch.  A note that is *still* short here was not saved by any of them, and the
    owner hears it as a click rather than as a note.  That is why the stage is last:
    deleting earlier would throw away a 40 ms fragment that was about to become a
    240 ms note.

    Three protections, and they are the whole point of the rule:

    * **Percussion is never touched.**  A hi-hat is 40 ms long by nature; the length of
      a hit is not the length of a note, and a sweep that read the kit by duration
      would erase the groove (326 hits on the test recording, most of them "too
      short").  Stems in :data:`~sunomidi_stemscribe.velocity.PERCUSSION_STEMS` are skipped
      whole, whatever the threshold.
    * **A tremolo is a technique.**  Three or more repeats of one pitch with equal
      steps (within ``tremolo_tolerance_s``) are a deliberate shake; the sweep marks
      the whole run and keeps every one of its notes however short they are — the
      same run the motor ceiling protects, for the same reason.
    * **A chord is a body.**  Notes attacking within ``chord_window_s`` of one another
      form a chord, and the chord as a whole matters more than the length of one of
      its voices: an inner string of a strum is short because it is damped, not
      because the model invented it.  A chord of two or more *different* pitches is
      therefore kept whole; a pair of the same pitch is not a chord (it is a duplicate
      the earlier stages should have folded) and is not sheltered here.

    ``threshold_s=None`` (mode ``off``) drops nothing.  Returns
    :class:`DropShortReport` with the count per stem and every dropped note.
    """
    report = DropShortReport(mode=mode)
    if mode not in DROP_SHORT_MODES:
        expected = ", ".join(DROP_SHORT_MODES)
        raise ValueError(f"drop_short must be one of {expected}, got {mode!r}")
    if threshold_s is None or mode == "off":
        return report
    report.applied = True
    report.threshold_ms = _ms(threshold_s)
    report.chord_window_ms = _ms(chord_window_s)

    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected or note.stem in PERCUSSION_STEMS:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    for stem, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda item: item.start)
        chord_body: set[int] = set()
        for chord in chords_of(ordered, chord_window_s):
            members = chord._alive  # noqa: SLF001 - the module's own chord type
            if len({note.pitch for note in members}) >= 2:
                chord_body.update(id(note) for note in members)
        tremolo: set[int] = set()
        by_pitch: dict[int, list[NoteEvent]] = {}
        for note in ordered:
            by_pitch.setdefault(note.pitch, []).append(note)
        for sequence in by_pitch.values():
            marked = tremolo_mask(
                sequence, series=tremolo_series, tolerance_s=tremolo_tolerance_s
            )
            tremolo.update(id(note) for note, flag in zip(sequence, marked) if flag)

        doomed: list[NoteEvent] = []
        for note in ordered:
            if note.duration >= threshold_s - DURATION_EPS_S:
                continue
            if id(note) in tremolo:
                report.kept_tremolo[stem] = report.kept_tremolo.get(stem, 0) + 1
                continue
            if id(note) in chord_body:
                report.kept_chord[stem] = report.kept_chord.get(stem, 0) + 1
                continue
            doomed.append(note)
        for note in doomed:
            report.removed.append(
                {
                    "stem": stem,
                    "pitch": note.pitch,
                    "start": round(note.start, 3),
                    "velocity": note.velocity,
                    "duration_ms": round(note.duration * 1000.0, 1),
                }
            )
            _drop(note, REASON_DROP_SHORT)
        if doomed:
            report.per_stem[stem] = len(doomed)
    return report


def velocity_floor(
    notes: Sequence[NoteEvent],
    percentile: float | None = None,
    settings: Settings | HumanizeSettings | None = None,
) -> float:
    """Velocity at ``percentile`` over every accepted note of the song.

    Song-wide, not per stem: "20 %" has to mean the same thing in every track, and
    a quiet bass track must not have its own floor dragged down to its own noise.
    """
    config = _humanize_settings(settings)
    share = config.quiet_percentile if percentile is None else float(percentile)
    values = sorted(note.velocity for note in notes if not note.rejected)
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    rank = (len(values) - 1) * (share / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    fraction = rank - lower
    return float(values[lower] + (values[upper] - values[lower]) * fraction)


# --- align ----------------------------------------------------------------------


@dataclass(slots=True)
class AlignReport:
    """What the alignment measured and moved, per stem, in seconds."""

    #: stem -> median offset from the grid before the shift.
    before: dict[str, float] = field(default_factory=dict)
    #: stem -> shift applied (positive moves the stem later).
    shift: dict[str, float] = field(default_factory=dict)
    #: stem -> median offset after the shift, re-measured, not assumed.
    after: dict[str, float] = field(default_factory=dict)
    #: stem -> how far from the reference the stem ended up, in seconds.
    residual: dict[str, float] = field(default_factory=dict)
    #: stem with the most notes; every other stem is brought to its median.
    reference: str | None = None
    warnings: list[str] = field(default_factory=list)


def align_stems(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
    *,
    max_shift_s: float = 0.040,
) -> AlignReport:
    """Compensate the systematic per-stem latency against the 1/16 grid.

    Each stem's median distance from its nearest grid position is that
    instrument's model latency.  The stem with the most notes is the reference —
    more notes mean a more reliable median, and it is the one a listener locks
    onto — and every other stem is moved by the *difference of the medians*, so the
    tracks end up sharing one offset.

    A difference of ``max_shift_s`` or more is not latency: it is a genuinely
    different placement (swing, rubato, a whole wrong bar).  Such a stem is left
    alone and a warning is recorded — silently dragging a swung part onto a
    straight grid would be worse than the original misalignment.

    Percussion is measured and shifted by the same rule.  The owner's complaint is
    exactly that the kit does not sit with the bass and the piano; aligning only
    the melodic stems would leave that difference untouched.
    """
    report = AlignReport()
    offsets = {
        stem: value
        for stem, value in measure_stem_offsets(notes, grid).items()
        if value is not None
    }
    report.before = dict(offsets)
    if len(offsets) < 2:
        # One stem (or none): there is no difference to compensate, and dragging a
        # single stem onto the grid is not what this stage promises.
        report.after = dict(offsets)
        return report

    counts: dict[str, int] = {}
    for note in notes:
        if not note.rejected:
            stem = note.stem or "track"
            counts[stem] = counts.get(stem, 0) + 1
    reference = max(counts, key=lambda stem: (counts[stem], stem))
    anchor = offsets.get(reference)
    report.reference = reference
    if anchor is None:  # pragma: no cover - the reference always has notes
        report.after = dict(offsets)
        return report

    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            grouped.setdefault(note.stem or "track", []).append(note)

    for stem, offset in offsets.items():
        if stem == reference:
            report.after[stem] = offset
            report.residual[stem] = 0.0
            continue
        difference = offset - anchor
        if abs(difference) >= max_shift_s:
            report.warnings.append(
                f"{stem}: сдвиг {difference * 1000.0:+.1f} мс от «{reference}» больше "
                f"{max_shift_s * 1000.0:.0f} мс — это не латентность модели, стем не двигаем"
            )
            report.after[stem] = offset
            report.residual[stem] = abs(difference)
            continue
        shift, residual = _verified_shift(
            grouped[stem], grid, anchor, difference, max_shift_s
        )
        if shift:
            for note in grouped[stem]:
                note.start = max(0.0, note.start + shift)
                note.end = max(note.start + 0.001, note.end + shift)
        report.shift[stem] = shift
        report.after[stem] = offset + shift if shift else offset
        report.residual[stem] = residual
        if residual > ALIGN_WARN_RESIDUAL_S:
            report.warnings.append(
                f"{stem}: после сдвига {shift * 1000.0:+.1f} мс медиана осталась в "
                f"{residual * 1000.0:.1f} мс от «{reference}» — онсеты стема размыты по "
                "сетке 1/16, точного сдвига у него нет"
            )
    return report


def _verified_shift(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
    anchor: float,
    difference: float,
    max_shift_s: float,
) -> tuple[float, float]:
    """Pick the shift that really brings the stem's median to ``anchor``.

    Subtracting the difference of the medians is the rule, but the offset is a
    sawtooth: a note near the halfway point between two grid lines jumps a whole
    step when it is moved, so the median does not travel by the amount it was given
    (measured on the test recording: bass asks for 13.7 ms and its median moves 4.6).
    So every candidate is *measured* as if it had been applied, and the one that
    ends closest to the anchor wins; a shift that would make the alignment worse is
    discarded.  Returns ``(shift, residual)``.
    """
    best_shift = 0.0
    best_error = abs(difference)
    for factor in (1.0, 0.75, 1.25, 0.5):
        candidate = -difference * factor
        if abs(candidate) > max_shift_s:
            continue
        measured = median_offset(notes, grid, shift=candidate)
        if measured is None:  # pragma: no cover - the group always has notes
            continue
        error = abs(measured - anchor)
        if error < best_error - 1e-4:
            best_shift, best_error = candidate, error
    return best_shift, best_error


# --- quantize -------------------------------------------------------------------


#: Quantisation of the kit: which percussion attacks the grid may move.
#:
#: The owner's split, and the reason the stage has a separate mode at all: a kick
#: and a snare mark the beat, a hat and a cymbal play around it.  Measured on the
#: test recording, snapping every piece moved 280 of 326 hits by up to 51 ms — the
#: hat pattern came back straight, and the groove with it went.

#: Family names of one percussion hit, in the order the sidecar lists them.
PERCUSSION_FAMILIES: Final[tuple[str, ...]] = ("kick_snare", "hihat", "other")


def percussion_family(pitch: int) -> str:
    """Family of a GM percussion note: ``kick_snare``, ``hihat`` or ``other``.

    ``other`` is everything else on the kit — toms, cowbell, tambourine, the whole
    rest of the GM map — and it is *not* snapped either in ``kick_snare``: the
    owner asked for the two pieces that mark the beat, not for "a drum may be
    moved unless it happens to be metal".
    """
    if pitch in GM_KICK_SNARE_NOTES:
        return "kick_snare"
    if pitch in GM_HIHAT_CYMBAL_NOTES:
        return "hihat"
    return "other"


def percussion_pitch_quantized(stem: str | None, pitch: int, mode: str) -> bool:
    """Whether the quantiser may move this attack, given the percussion mode.

    Melodic stems are quantised always — the mode is about the kit only, and a
    bass line is not a groove that gets flattened, it is a note that has to start
    where the count says.  On percussion:

    * ``all`` — the whole kit, the way the stage behaved before the split;
    * ``kick_snare`` (default) — only the GM kick and snare notes; hats, cymbals,
      toms and the rest keep the position they were played at;
    * ``off`` — nothing on the kit moves at all.
    """
    if mode not in QUANTIZE_PERCUSSION_MODES:
        expected = ", ".join(QUANTIZE_PERCUSSION_MODES)
        raise ValueError(f"quantize_percussion must be one of {expected}, got {mode!r}")
    if stem not in PERCUSSION_STEMS:
        return True
    if mode == "all":
        return True
    if mode == "off":
        return False
    return pitch in GM_KICK_SNARE_NOTES


@dataclass(slots=True)
class PercussionHit:
    """One percussion attack exactly as the quantiser saw it.

    ``offset_s`` is the signed distance to the nearest grid line at that moment; it
    is kept so the sidecar can report the *same* hits before and after the grid move
    instead of re-measuring a different set.
    """

    note: NoteEvent
    family: str
    start_s: float
    offset_s: float | None


def snapshot_percussion(
    notes: Sequence[NoteEvent], grid: Sequence[float]
) -> list[PercussionHit]:
    """Every accepted percussion attack with its family and its distance to the grid.

    Called immediately before :func:`quantize_notes`, so the offsets are the ones
    the model/alignment left and the starts are what the quantiser has to decide
    about.  A note that is not percussion is not in the list at all.
    """
    hits: list[PercussionHit] = []
    for note in notes:
        if note.rejected or note.stem not in PERCUSSION_STEMS:
            continue
        position = nearest_grid(note.start, grid) if grid else None
        hits.append(
            PercussionHit(
                note=note,
                family=percussion_family(note.pitch),
                start_s=note.start,
                offset_s=None if position is None else note.start - position,
            )
        )
    return hits


@dataclass(slots=True)
class PercussionQuantizeReport:
    """What the percussion mode did — the ``percussion_quantize`` block of the sidecar.

    The number the owner asked for is :attr:`hihat_untouched` together with
    :attr:`hihat_offset_before_ms`/:attr:`hihat_offset_after_ms`: how many hat and
    cymbal hits were left where they were played, and how far from the grid they
    sit.  Under ``all`` those hits are moved and the offsets collapse towards zero —
    which is exactly the groove the mode exists to protect.
    """

    mode: str = "kick_snare"
    #: whether the quantiser ran at all (a missing grid or ``--quantize off`` skips it).
    applied: bool = False
    #: family -> accepted hits the quantiser looked at.
    hits: dict[str, int] = field(default_factory=dict)
    #: family -> hits it actually moved.
    quantized: dict[str, int] = field(default_factory=dict)
    #: family -> median signed distance from the grid before the move, in seconds.
    offset_before: dict[str, float | None] = field(default_factory=dict)
    #: family -> median signed distance from the grid after the move, in seconds.
    offset_after: dict[str, float | None] = field(default_factory=dict)
    #: family -> median absolute move applied to the hits that did move, in seconds.
    shift: dict[str, float] = field(default_factory=dict)

    @property
    def hihat_untouched(self) -> int:
        """Hat and cymbal hits the mode left where the drummer played them."""
        return self.hits.get("hihat", 0) - self.quantized.get("hihat", 0)

    @property
    def untouched_total(self) -> int:
        """Percussion hits left untouched, of every family."""
        return sum(
            self.hits.get(family, 0) - self.quantized.get(family, 0)
            for family in PERCUSSION_FAMILIES
        )

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``percussion_quantize`` block: mode, per family, headline."""
        return {
            "mode": self.mode,
            "applied": self.applied,
            "families": {
                family: {
                    "hits": self.hits.get(family, 0),
                    "quantized": self.quantized.get(family, 0),
                    "untouched": self.hits.get(family, 0) - self.quantized.get(family, 0),
                    "offset_before_ms": _ms(self.offset_before.get(family)),
                    "offset_after_ms": _ms(self.offset_after.get(family)),
                    "shift_median_ms": _ms(self.shift.get(family, 0.0)),
                }
                for family in PERCUSSION_FAMILIES
            },
            # The two numbers of the report to the owner: how much of the groove was
            # left alive, and how far off the grid that groove still sits.
            "hihat_untouched": self.hihat_untouched,
            "hihat_offset_ms": _ms(self.offset_after.get("hihat")),
            "untouched_total": self.untouched_total,
        }


def measure_percussion_quantize(
    hits: Sequence[PercussionHit],
    grid: Sequence[float],
    *,
    mode: str,
    applied: bool = True,
) -> PercussionQuantizeReport:
    """Compare the percussion attacks with the snapshot and report what moved.

    A hit counts as *moved* when its start differs from the start recorded before the
    quantiser ran — measured, not taken from the quantiser's own counters, because
    the point of this block is to be the evidence for a listening complaint.  The
    offsets after the move are re-measured on the same notes.
    """
    report = PercussionQuantizeReport(
        mode=mode,
        applied=applied,
        hits={family: 0 for family in PERCUSSION_FAMILIES},
        quantized={family: 0 for family in PERCUSSION_FAMILIES},
    )
    shifts: dict[str, list[float]] = {family: [] for family in PERCUSSION_FAMILIES}
    before: dict[str, list[float]] = {family: [] for family in PERCUSSION_FAMILIES}
    after: dict[str, list[float]] = {family: [] for family in PERCUSSION_FAMILIES}

    for hit in hits:
        family = hit.family
        report.hits[family] = report.hits.get(family, 0) + 1
        if hit.offset_s is not None:
            before[family].append(hit.offset_s)
        moved = abs(hit.note.start - hit.start_s) > QUANTIZE_EPS_S
        if moved:
            report.quantized[family] = report.quantized.get(family, 0) + 1
            shifts[family].append(abs(hit.note.start - hit.start_s))
        if grid:
            position = nearest_grid(hit.note.start, grid)
            if position is not None:
                after[family].append(hit.note.start - position)

    for family in PERCUSSION_FAMILIES:
        report.offset_before[family] = float(median(before[family])) if before[family] else None
        report.offset_after[family] = float(median(after[family])) if after[family] else None
        report.shift[family] = float(median(shifts[family])) if shifts[family] else 0.0
    return report


def quantize_notes(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
    *,
    step_s: float,
    max_share: float = 0.30,
    percussion: str = "all",
) -> dict[str, int]:
    """Snap attacks to the grid when the move stays inside ``max_share`` of a step.

    Two guards, both from the owner's rule "только если сдвиг уменьшает отклонение
    от сетки":

    * the move must stay inside ``max_share`` of a step — a note further than that
      was not played on the grid (or the grid is wrong there), and pulling it in
      would turn a deliberate placement into a mistake;
    * the chosen line must be *strictly* nearer than the other neighbour.  The grid
      follows every tracked beat and is therefore not uniform, so an attack can sit
      exactly halfway between two sixteenths; there the machine's choice is
      arbitrary, and an arbitrary move is not an improvement — the player's position
      is kept.

    ``percussion`` decides which percussion attacks take part (see
    :func:`percussion_pitch_quantized`): ``kick_snare`` by default, so a hat stays
    where it was played while a kick is put on the count; ``all`` for the old
    behaviour, ``off`` to leave the kit alone.  Melodic stems are always quantised.

    The note keeps its length, so only its position moves; the legato touch-up pass
    that follows is what keeps the joints closed after the move.

    Returns ``{stem: notes moved}``.
    """
    moved: dict[str, int] = {}
    if not grid or step_s <= 0.0:
        return moved
    if percussion not in QUANTIZE_PERCUSSION_MODES:
        expected = ", ".join(QUANTIZE_PERCUSSION_MODES)
        raise ValueError(f"quantize_percussion must be one of {expected}, got {percussion!r}")
    limit = max_share * step_s
    for note in notes:
        if note.rejected:
            continue
        if not percussion_pitch_quantized(note.stem, note.pitch, percussion):
            continue
        target = nearest_grid(note.start, grid)
        if target is None:  # pragma: no cover - guarded by the grid check above
            continue
        delta = target - note.start
        if abs(delta) > limit or abs(delta) < QUANTIZE_EPS_S:
            continue
        if not _strictly_nearer(note.start, grid, target):
            continue
        duration = max(note.end - note.start, 0.001)
        note.start = max(0.0, target)
        note.end = note.start + duration
        moved[note.stem] = moved.get(note.stem, 0) + 1
    return moved


def _strictly_nearer(time_s: float, grid: Sequence[float], target: float) -> bool:
    """True when ``target`` is the closer of the two grid lines around ``time_s``.

    A tie (the attack sits halfway between two lines) means the grid does not know
    which line the player meant, and moving on a coin flip is worse than leaving
    the attack where it is.
    """
    index = bisect_left(grid, time_s)
    before = grid[index - 1] if index > 0 else None
    after = grid[index] if index < len(grid) else None
    other = after if before is not None and abs(target - before) < 1e-12 else before
    if other is None:
        return True
    return abs(time_s - target) + 1e-9 < abs(time_s - other)


# --- split by note length -------------------------------------------------------


@dataclass(slots=True)
class SplitReport:
    """What a split stage did — the ``split`` block of ``humanize.json``.

    Two bases write into this report: the legacy length threshold
    (``--split-duration``, ``mode`` = ``auto``/``off``/a number), the weighted
    score (``--split-basis weights``, ``mode`` = ``weights``) and the owner's two-way
    median rule (``--split-basis median``, ``mode`` = ``median``, the halves are
    ``.long``/``.short``).  Every base keeps the other bases' fields at their zero so
    the sidecar keeps one shape and an old consumer is not surprised.
    """

    #: ``off``, ``auto``, the explicit threshold as text (``250``), ``weights`` or
    #: ``median``.
    mode: str = "off"
    #: threshold the stems were divided at, milliseconds (legacy base and ``median``).
    threshold_ms: float | None = None
    #: whether any stem was actually divided.
    applied: bool = False
    #: original stem -> its numbers; see :meth:`as_dict`.
    stems: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: notes that went to ``<stem>.acc`` (the accompaniment) and ``<stem>.lead``.
    acc: int = 0
    lead: int = 0
    #: chords (one attack within ±15 ms) seen in the divided stems...
    chords: int = 0
    #: ...and how many of them had notes on both sides of the threshold, i.e. would
    #: have been torn in two tracks without the body rule.
    would_tear: int = 0
    #: weighted base: half-width of the harmonic-attack window, milliseconds.
    harmony_ms: float | None = None
    #: weighted base: what the features were measured on — ``raw``, i.e. the notes as
    #: transcribed before the normalisation stage stretched them (see
    #: :class:`RawFeatureIndex`).
    basis: str = ""
    #: weighted base: the seven weights the features were scaled with.
    weights: dict[str, float] = field(default_factory=dict)
    #: weighted base: version of the feature transforms (see
    #: :data:`SPLIT_FEATURE_VERSION`), so two sidecars can be compared honestly.
    feature_version: str = ""
    #: weighted base: the thresholds the k decision used — the gap between centroids
    #: and the smallest share a cluster may own.
    gap_min: float | None = None
    group_share_min: float | None = None
    #: weighted base: fingerprint of the notes the split actually saw. Two runs of the
    #: same song with the same hash must produce the same tracks.
    notes_hash: str = ""
    #: weighted base: the notes and the seven features each of them carried, so a
    #: clustering report can be reproduced (``stem -> [row, ...]``).
    features: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: weighted base: how much of the split survived a perturbation of the note set
    #: (``stem -> {runs, role_flip_share, roles_lost}``); an unstable split falls back
    #: to one track with a warning instead of silently merging a line into the chords.
    stability: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: weighted base: new track name -> notes in it (``other.pad``: 171, ...).
    tracks: dict[str, int] = field(default_factory=dict)
    #: weighted base: overlap polyphony of every candidate note, song-wide, measured
    #: on the **raw** durations: ``single`` (no other note overlaps), ``two_plus``, the
    #: exact histogram, ``mean_voices`` (cap 4) and the uncapped ``mean_polyphony``.
    polyphony: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        """Whether the mode asked for a split at all (``off`` did not)."""
        return self.mode != "off"

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``split`` block of ``humanize.json``."""
        return {
            "mode": self.mode,
            "enabled": self.enabled,
            "applied": self.applied,
            "threshold_ms": self.threshold_ms,
            "harmony_ms": self.harmony_ms,
            "basis": self.basis,
            "feature_version": self.feature_version,
            "weights": self.weights,
            "thresholds": {
                "centroid_gap_min": self.gap_min,
                "min_cluster_share": self.group_share_min,
            },
            "notes_hash": self.notes_hash,
            "features": self.features,
            "stability": self.stability,
            "acc": self.acc,
            "lead": self.lead,
            "tracks": self.tracks,
            "polyphony": self.polyphony,
            "chords": {"total": self.chords, "torn_without_grouping": self.would_tear},
            "stems": self.stems,
            "warnings": list(self.warnings),
        }


def split_by_duration(
    notes: Sequence[NoteEvent],
    threshold_s: float,
    *,
    stems: Sequence[str] | None = None,
    chord_window_s: float = 0.015,
) -> SplitReport:
    """Give every accepted note the suffix its length earns.

    A note at least ``threshold_s`` long is the **accompaniment** — a chord, a
    pad, a held underlay — and becomes ``<stem>.acc``; a shorter one is the
    **melody** — a solo line, a counter-melody, a fill — and becomes
    ``<stem>.lead``.  Only :attr:`~sunomidi_stemscribe.transcription.NoteEvent.stem` is
    rewritten: nothing is deleted or moved in time, so ``off`` puts the two halves
    back together exactly.

    **A chord is decided as a body.**  Notes whose attacks lie within
    ``chord_window_s`` of each other (the owner's ±15 ms — the width of a strum or
    a rolled chord, not of a played rhythm) form one chord, and the chord goes
    where the *median* duration of its notes says.  Judged note by note, a strum
    with a held top voice and three short inner strings would land half in each
    track and come back in the DAW as two attacks.  The chords that would have been
    torn this way are counted in :attr:`SplitReport.would_tear`.

    ``stems`` limits the rename to those stems (the caller has already decided
    which ones are dense enough and melodic enough); ``None`` renames every
    accepted note.
    """
    report = SplitReport(mode="ms", threshold_ms=_ms(threshold_s))
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    for stem, group in sorted(grouped.items()):
        chords = chords_of(group, chord_window_s)
        acc = lead = torn = 0
        for chord in chords:
            members = chord._alive  # noqa: SLF001 - the module's own chord type
            if not members:
                continue
            long_members = sum(
                1 for note in members if note.duration >= threshold_s - DURATION_EPS_S
            )
            if 0 < long_members < len(members):
                torn += 1
            accompaniment = median(note.duration for note in members) >= (
                threshold_s - DURATION_EPS_S
            )
            target = f"{stem}{SPLIT_SUFFIX_ACC if accompaniment else SPLIT_SUFFIX_LEAD}"
            for note in members:
                note.stem = target
            if accompaniment:
                acc += len(members)
            else:
                lead += len(members)
        report.stems[stem] = {
            "notes": len(group),
            "attack_rate": round(attack_density(group), 2),
            "acc": acc,
            "lead": lead,
            "chords": len(chords),
            "would_tear": torn,
        }
        report.acc += acc
        report.lead += lead
        report.chords += len(chords)
        report.would_tear += torn
    report.applied = bool(report.acc or report.lead)
    return report


# --- split at the median length ------------------------------------------------


#: What the median split's threshold is measured on, written into ``humanize.json``:
#: the notes **after** the normalisation (MERGE, LEGATO, MIN_DUR, ALIGN, QUANTIZE) but
#: **before** the short-note sweep had a chance to delete anything — the median of
#: what the stem plays, not of what survived the deletion.
SPLIT_BASIS_NORMALISED: Final[str] = "normalised"


def split_by_median(
    notes: Sequence[NoteEvent],
    *,
    bpm: float,
    settings: HumanizeSettings,
    thresholds: Mapping[str, float] | None = None,
    stems: Sequence[str] | None = None,
) -> SplitReport:
    """Divide every selected stem into **exactly two** tracks at its median length.

    The owner's second rule for ``other``: "ровно 2 дорожки: одна строжайшая и длинные
    ноты, вторая короткие ноты и тоже строгая".  No features, no k-means and no k:
    the threshold is the stem's own median note duration, every note at least that
    long becomes ``<stem>.long``, every shorter one ``<stem>.short``, and nothing
    else about a note changes — no attack moves.

    ``thresholds`` carries the medians the stage measured **before** the short-note
    sweep (:func:`humanize` measures them right after the normalisation), so the line
    between the halves is the median of what the stem *plays* and not of what survived
    the deletion — the sweep would otherwise raise the median of a stem and push its
    shortest real notes into the other half.  A direct call without it measures the
    medians on ``notes`` as they stand, which is the same number whenever no sweep ran
    before the split.

    The short half is then stretched to :meth:`HumanizeSettings.split_short_min_s` —
    the stem's own minimum note +20 %, capped at 250 ms — so a stub that just missed
    the median becomes a note instead of a click.  The stretch stops at the next
    attack of that half (:func:`enforce_min_duration`), so a fast run keeps the length
    the player gave it, and nothing is ever deleted: the owner asked for the stubs to
    become notes, not to disappear.

    A stem whose notes all have one length has no second half.  It stays whole and the
    report says why, instead of inventing an empty track.
    """
    report = SplitReport(mode="median", basis=SPLIT_BASIS_NORMALISED)
    base_min_s = settings.min_duration_s(bpm)
    short_min_s = settings.split_short_min_s(bpm)
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    measured: list[float] = []
    for stem, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda item: item.start)
        durations = [item.duration for item in ordered]
        threshold = (
            float(thresholds[stem])
            if thresholds is not None and stem in thresholds
            else float(median(durations))
        )
        long_notes = [
            item for item in ordered if item.duration >= threshold - DURATION_EPS_S
        ]
        short_notes = [
            item for item in ordered if item.duration < threshold - DURATION_EPS_S
        ]
        long_name = f"{stem}{SPLIT_SUFFIX_LONG}"
        short_name = f"{stem}{SPLIT_SUFFIX_SHORT}"
        row: dict[str, Any] = {
            "notes": len(ordered),
            "threshold_ms": _ms(threshold),
            "long": len(long_notes),
            "short": len(short_notes),
            "long_track": long_name,
            "short_track": short_name,
            # What each half is stretched to before the split is over: the two
            # numbers the owner asked to see next to the threshold.
            "min_duration_ms": {"long": _ms(base_min_s), "short": _ms(short_min_s)},
            "settings": {
                "play_speed": settings.play_speed,
                "play_speed_k": round(settings.play_speed_k(), 3),
                "drop_short": settings.drop_short,
                "key_filter": settings.key_filter,
            },
        }
        if not long_notes or not short_notes:
            report.stems[stem] = {**row, "applied": False}
            report.warnings.append(
                f"делить {stem} по медиане нечем: все {len(ordered)} нот одной "
                f"длины ({row['threshold_ms']} мс) — стем остался одной дорожкой"
            )
            continue
        for item in long_notes:
            item.stem = long_name
        for item in short_notes:
            item.stem = short_name
        stretched, _ = enforce_min_duration(
            notes,
            min_duration_s=short_min_s,
            stems=[short_name],
            chord_window_s=settings.split_chord_window_s,
        )
        report.stems[stem] = {
            **row,
            "applied": True,
            # The medians of the two tracks as they leave the stage, in milliseconds:
            # the number that says whether the halves really are long and short.
            "median_long_ms": _ms(median(item.duration for item in long_notes)),
            "median_short_ms": _ms(median(item.duration for item in short_notes)),
            "stretched_short": int(stretched.get(short_name, 0)),
        }
        report.tracks[long_name] = len(long_notes)
        report.tracks[short_name] = len(short_notes)
        measured.append(threshold)
        report.applied = True

    if measured:
        # One headline number for a run that divided several stems at different
        # medians: the widest line, as the short-note sweep reports its own.
        report.threshold_ms = _ms(max(measured))
    return report


# --- split a stem by the vertical ------------------------------------------------

#: What the vertical split measured on, written into ``humanize.json``: the notes as
#: they stand at the end of the stage — every other rule has run, the short-note sweep
#: included — because the question the block answers is how many sources the track
#: the owner is about to hear actually holds.
SPLIT_BASIS_STACKED: Final[str] = "stacked"


@dataclass(slots=True, frozen=True)
class StackMoment:
    """How one attack stands in the vertical — what the stack split reads per note.

    ``stack`` is the number of notes of the same stem that belong to this note's
    chord group: the notes whose sounding intervals overlap this one **and** whose
    lengths are comparable to it (within ``duration_tolerance`` of the shorter).  An
    arpeggio is a stack — its notes start one after another and sound together — while
    a long melody note over short chord stabs is not, because its length is not one of
    theirs.

    ``voices`` is how many notes of the stem were *already sounding* at this attack,
    whatever their length.  With overlapping intervals nearly every attack belongs to
    some stack, so this is the number the smoothing window votes on: it says whether the
    material at this attack is a chord under a moving line or a note on its own.

    ``attack_lock`` is the number of group members that also start within
    ``simultaneity_s`` (±30 ms) — the strength of the link, reported in the sidecar and
    decisive nowhere: a strum's own order (bottom string first) must not turn the first
    note of a chord into a melody.

    ``top`` says whether this note is the highest of its group, which is what the
    long-melody exception asks.
    """

    #: notes of the stem in this note's chord group, itself included.
    stack: int
    #: notes of the stem sounding at this attack, itself included, lengths ignored.
    voices: int
    #: group members that start within ``simultaneity_s`` of this attack, itself included.
    attack_lock: int
    #: whether this note is the highest of its group.
    top: bool


@dataclass(slots=True)
class SimultaneitySplitReport:
    """What the vertical split of a guitar stem did — the ``guitar_split`` block.

    Two sources of one stem are told apart by the **vertical**, not by length: a note
    that sounds together with another note of the stem is a chord tone of the rhythm
    guitar (a strum, a mute, a comped figure), a note that sounds alone is a melody
    note of the lead (a solo line, a melisma).  Length cannot make that call — a
    strummed chord is short, a held solo note is long, and both happen in either part —
    which is exactly why ``--preset two`` needs this block next to the median one.

    The block carries the two windows the decision was taken with, the note count of
    both tracks, and the one rule that overrides the vertical: the highest note of a
    stack that outlasts the stem's median note ×1.5 is the melody over the
    accompaniment (:attr:`top_voice_moved`).
    """

    #: ``simultaneity`` when the split was asked for, ``off`` when no stem asked.
    mode: str = "off"
    #: whether a stem was actually divided.
    applied: bool = False
    #: half-width of the "these two attacks are one strike" window, milliseconds: the
    #: *strength* of a link between two notes, reported and not decisive.
    simultaneity_ms: float | None = None
    #: how far two notes of one stack may differ in length, as a share of the shorter.
    duration_tolerance: float | None = None
    #: half-width of the smoothing window, milliseconds.
    smooth_ms: float | None = None
    #: share of stacked notes that sends a whole window to the rhythm track.
    rhythmic_share: float | None = None
    #: a top voice longer than this multiple of the stem's median note is a melody.
    top_voice_factor: float | None = None
    #: ``.rhythm``/``<stem>.lead`` -> notes in that track.
    tracks: dict[str, int] = field(default_factory=dict)
    #: notes that went to the rhythm and to the lead track, over every stem.
    rhythm: int = 0
    lead: int = 0
    #: notes the top-voice rule moved from the rhythm track to the lead one.
    top_voice_moved: int = 0
    #: stem -> its numbers; see :meth:`as_dict`.
    stems: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        """Whether a stem asked for the vertical split at all."""
        return self.mode != "off"

    def as_dict(self) -> dict[str, Any]:
        """Payload of the ``guitar_split`` block of ``humanize.json``."""
        return {
            "mode": self.mode,
            "enabled": self.enabled,
            "applied": self.applied,
            "basis": SPLIT_BASIS_STACKED,
            "simultaneity_ms": self.simultaneity_ms,
            "duration_tolerance": self.duration_tolerance,
            "smooth_ms": self.smooth_ms,
            "rhythmic_share": self.rhythmic_share,
            "top_voice_factor": self.top_voice_factor,
            "tracks": self.tracks,
            "rhythm": self.rhythm,
            "lead": self.lead,
            "top_voice_moved": self.top_voice_moved,
            "stems": self.stems,
            "warnings": list(self.warnings),
        }


def stack_moments(
    ordered: Sequence[NoteEvent],
    window_s: float,
    *,
    duration_tolerance: float = 0.35,
) -> list[StackMoment]:
    """The vertical standing of every attack of one stem, in start order.

    ``ordered`` must be sorted by start (the caller sorts); every note is compared with
    every other note of the same stem, which is a few hundred comparisons for a guitar
    and needs no index.

    Two notes are one chord group member pair when their sounding intervals overlap by
    more than :data:`TOUCH_EPS_S` — a note that merely touches the next one is a line,
    not a chord — **and** their durations agree within ``duration_tolerance`` of the
    shorter one.  The window ``window_s`` only counts the attacks that also coincide,
    which the report shows as the strength of the link.
    """
    moments: list[StackMoment] = []
    for index, note in enumerate(ordered):
        members = [
            other
            for position, other in enumerate(ordered)
            if position != index
            and _overlaps(note, other)
            and _comparable_durations(
                note.duration, other.duration, duration_tolerance
            )
        ]
        # How many notes sound at this attack, whatever they last: the count the
        # smoothing window votes on.  Length is not filtered here — a long melody note
        # over short stabs *is* heard together with them, and the window must know it;
        # it is the per-note *stack* that refuses to call the melody one of their voices.
        voices = sum(
            1
            for position, other in enumerate(ordered)
            if position != index
            and other.start <= note.start + DURATION_EPS_S
            and other.end > note.start + DURATION_EPS_S
        )
        locked = sum(
            1
            for other in members
            if abs(other.start - note.start) <= window_s + DURATION_EPS_S
        )
        top = note.pitch >= max(
            (other.pitch for other in members), default=note.pitch - 1
        )
        moments.append(
            StackMoment(
                stack=len(members) + 1,
                voices=voices + 1,
                attack_lock=locked + 1,
                top=top,
            )
        )
    return moments


def _overlaps(left: NoteEvent, right: NoteEvent) -> bool:
    """Whether the sounding intervals of two notes share a real stretch of time."""
    return min(left.end, right.end) - max(left.start, right.start) > TOUCH_EPS_S


def _comparable_durations(first: float, second: float, tolerance: float) -> bool:
    """Whether two notes last about as long — the second half of the stack test.

    The shorter note is the yardstick: ``longer <= shorter × (1 + tolerance)``, so
    ±35 % means the pair is within 1 : 1.35.  A pair of zero-length notes (debris the
    cleanup has not seen yet) counts as comparable only with each other.
    """
    shorter, longer = (first, second) if first <= second else (second, first)
    if shorter <= DURATION_EPS_S:
        return longer <= DURATION_EPS_S
    return longer <= shorter * (1.0 + tolerance) + DURATION_EPS_S


def stack_share(
    starts: Sequence[float], votes: Sequence[bool], index: int, window_s: float
) -> float:
    """Share of ``votes`` among the notes within ±``window_s`` of one attack.

    ``starts`` is the sorted start list of the same stem and ``votes`` the flag of
    every attack in that order — for this stage, "another note of the stem is sounding
    at this attack" (:attr:`StackMoment.voices` ≥ 2).  The window is found by two
    bisections and a slice; the attack itself is part of its own window, because a note
    is not an exception to the material around it.
    """
    start = starts[index]
    low = bisect_left(starts, start - window_s - DURATION_EPS_S)
    high = bisect_right(starts, start + window_s + DURATION_EPS_S)
    span = votes[low:high]
    if not span:
        return 0.0
    return sum(span) / len(span)


def split_by_simultaneity(
    notes: Sequence[NoteEvent],
    *,
    settings: GuitarSplitSettings | None = None,
    stems: Sequence[str] | None = None,
) -> SimultaneitySplitReport:
    """Divide a guitar stem into its two sources by the vertical.

    The owner's third listening of ``track2``: the ``guitar`` stem of the 6-source
    model holds a rhythm guitar and a solo, and "всё ещё просится разделить на 2
    гитары".  A note that belongs to a chord group — another note of the same stem
    sounds *with* it and lasts about as long (:func:`stack_moments`, overlap plus
    ±35 % of length) — is a chord tone and goes to ``<stem>.rhythm``; a note that
    sounds alone goes to ``<stem>.lead``.

    The decision is smoothed over time (:func:`stack_share`, ±0.75 s): when 70 % of
    the notes of the window around an attack are sounded together with another note at
    their own start, the whole window is rhythm, so one passing tone between two chords
    does not jump out into the solo track.  The one per-note exception is the top voice
    — the highest note of its stack that also lasts longer than the stem's median note
    ×1.5 is the melody played over the accompaniment and goes to lead even inside a
    chord.

    Only :attr:`~sunomidi_stemscribe.transcription.NoteEvent.stem` is rewritten: no note is
    deleted, moved or stretched, and a run that finds only one of the two sources
    changes nothing at all (the stem stays whole and the report says which half is
    missing) — an empty track would lie about the material.
    """
    config = settings or GuitarSplitSettings()
    report = SimultaneitySplitReport(
        mode="simultaneity",
        simultaneity_ms=_ms(config.simultaneity_s),
        duration_tolerance=config.duration_tolerance,
        smooth_ms=_ms(config.smooth_s),
        rhythmic_share=config.rhythmic_share,
        top_voice_factor=config.top_voice_factor,
    )
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    for stem, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda item: (item.start, item.pitch))
        starts = [item.start for item in ordered]
        moments = stack_moments(
            ordered,
            config.simultaneity_s,
            duration_tolerance=config.duration_tolerance,
        )
        stacked = [moment.stack >= 2 for moment in moments]
        # What the window votes on: another note of its own stack already sounding at
        # this attack.  Counting stacked notes instead would vote yes almost always —
        # that is the whole reason the owner asked for this measure.
        together = [moment.voices >= 2 for moment in moments]
        median_s = float(median(item.duration for item in ordered))
        top_min_s = median_s * config.top_voice_factor
        rhythm_indices: list[int] = []
        lead_indices: list[int] = []
        moved = from_window = by_vertical = 0
        for index, note in enumerate(ordered):
            share = stack_share(starts, together, index, config.smooth_s)
            rhythmic = stacked[index] or share >= config.rhythmic_share - 1e-12
            if rhythmic and not stacked[index]:
                from_window += 1        # saved from the solo by the window, not by its stack
            # The highest note of its stack, held longer than the stem's median note
            # by half: the melody over the accompaniment, whatever the vertical says.
            top_voice = (
                moments[index].top
                and note.duration > top_min_s + DURATION_EPS_S
            )
            if top_voice and rhythmic:
                moved += 1
            if rhythmic and not top_voice:
                rhythm_indices.append(index)
            else:
                lead_indices.append(index)
                if not rhythmic and not top_voice:
                    by_vertical += 1    # the vertical itself, not the melody exception
        rhythm_name = f"{stem}{SPLIT_SUFFIX_RHYTHM}"
        lead_name = f"{stem}{SPLIT_SUFFIX_LEAD}"
        row: dict[str, Any] = {
            "notes": len(ordered),
            "median_ms": _ms(median_s),
            "top_voice_min_ms": _ms(top_min_s),
            "stacked": sum(stacked),
            "single": len(ordered) - sum(stacked),
            #: notes with another note of the stem sounding at their attack — the number
            #: the smoothing window votes on.
            "sounded_together": sum(together),
            #: notes the smoothing window kept in the rhythm track although they stand
            #: alone — the reason the window exists.
            "kept_in_rhythm_by_window": from_window,
            "mean_stack": round(sum(item.stack for item in moments) / len(moments), 2),
            "mean_voices": round(sum(item.voices for item in moments) / len(moments), 2),
            #: how often the stack members also struck together (±30 ms) — the strength
            #: of the link, the one number the attack window still answers.
            "mean_attack_lock": round(
                sum(item.attack_lock for item in moments) / len(moments), 2
            ),
            "rhythm": len(rhythm_indices),
            "lead": len(lead_indices),
            "lead_by_vertical": by_vertical,
            "top_voice_moved": moved,
            "rhythm_track": rhythm_name,
            "lead_track": lead_name,
        }
        if not rhythm_indices or not lead_indices:
            # All of it sounds together (a comped figure, a synth pad) or none of it
            # does (a solo): one source, one track, and the block says which half is
            # missing instead of inventing an empty track.
            missing = "стеков нет (всё одиночные ноты)" if not rhythm_indices else (
                "соло-нот нет (всё звучит стеками)"
            )
            report.stems[stem] = {**row, "applied": False}
            report.warnings.append(
                f"делить {stem} по вертикали нечем: {missing} — стем остался одной "
                f"дорожкой ({len(ordered)} нот)"
            )
            continue
        for index in rhythm_indices:
            ordered[index].stem = rhythm_name
        for index in lead_indices:
            ordered[index].stem = lead_name
        report.stems[stem] = {**row, "applied": True}
        report.tracks[rhythm_name] = len(rhythm_indices)
        report.tracks[lead_name] = len(lead_indices)
        report.rhythm += len(rhythm_indices)
        report.lead += len(lead_indices)
        report.top_voice_moved += moved
        report.applied = True
        if not by_vertical:
            # The vertical found nothing to give the solo: a stem that is stacked
            # from end to end is one player (a comped figure, a synth layer), and its
            # lead track is the melody exception alone.  Worth a line, because the
            # owner cannot hear where the two tracks came from.
            report.warnings.append(
                f"{stem}: одиночных нот по вертикали нет, дорожка {lead_name} собрана "
                f"только правилом верхнего голоса ({len(lead_indices)} нот) — "
                f"стеков {sum(stacked)} из {len(ordered)}"
            )
    return report


# --- split by a weighted score --------------------------------------------------

#: Pitch intervals of a chord heard as harmony rather than as a line: minor third,
#: major third, fourth, fifth, minor sixth, major sixth, octave, and their
#: compounds (9, 14, 15, 16 semitones = a ninth, a tenth, an eleventh, a twelfth).
HARMONIC_INTERVALS: Final[frozenset[int]] = frozenset({3, 4, 5, 7, 8, 9, 12, 14, 15, 16})

#: Version of the feature transforms the weighted split uses. Bump it whenever the
#: transform or the weights change: the sidecar then says which numbers produced the
#: cluster report, and two runs from different builds can be compared honestly.
SPLIT_FEATURE_VERSION: Final[str] = "fixed-v2"

#: Weights of the seven feature axes; they sum to 1.0 and are read as contributions to
#: the **squared** distance, so an axis is scaled by ``sqrt(w)``.
#: the sidecar writes every centroid under these names.
SPLIT_FEATURES: Final[tuple[str, ...]] = (
    "duration",
    "top_voice",
    "polyphony",
    "attack_harmony",
    "velocity",
    "register",
    "metrical_position",
)

#: Position of every coordinate inside :data:`SPLIT_FEATURES`.  The cluster naming
#: reads the axes by name, so reordering the tuple cannot silently swap two of them.
FEATURE_INDEX: Final[dict[str, int]] = {
    name: position for position, name in enumerate(SPLIT_FEATURES)
}

#: What the weighted split's features are measured on, written into ``humanize.json``:
#: the notes as transcribed, before MERGE/LEGATO/MIN_DUR/QUANTIZE stretch them.
SPLIT_BASIS_RAW: Final[str] = "raw"


def top_voice_flags(
    notes: Sequence[NoteEvent], neighbours: Sequence[Sequence[int]]
) -> list[float]:
    """``1.0`` for the highest note of every sounding stack, ``0.0`` for those under it.

    ``neighbours`` is the overlap graph of :func:`_overlap_neighbours`, so the stack
    of a note is the note plus everything it sounds together with (at least 20 ms of
    shared sound).  The owner's rule: the top note of a stack is almost always the
    melody or the counter-melody, and the notes below it are the accompaniment —
    which is the only thing that tells a lead line from an inner voice of the same
    length and loudness.  A lone note is the top of its own one-note stack.

    Ties are broken by the earlier attack and then by the order in ``notes``, so a
    doubled pitch has exactly one top voice and two runs always agree.  Returned in
    the order of ``notes``.
    """
    flags: list[float] = []
    for index, note in enumerate(notes):
        best = (-note.pitch, note.start, index)
        winner = index
        for other in neighbours[index]:
            candidate = (-notes[other].pitch, notes[other].start, other)
            if candidate < best:
                best, winner = candidate, other
        flags.append(1.0 if winner == index else 0.0)
    return flags


@dataclass(slots=True)
class RawNoteFeatures:
    """One note's features **as transcribed**, before MERGE/LEGATO/MIN_DUR/QUANTIZE.

    Everything the weighted split clusters is read from here and not from the note
    itself: the normalisation stage stretches a tail by the ``play-speed`` profile
    and by legato, and a stretched tail is how a single line came to look like a
    thirteen-voice chord (a hand takes four).  The pitch and the attack never move,
    so those two are the same before and after; the length and the overlap are not.
    """

    #: length of the note as the model reported it, seconds.
    duration: float
    #: number of *other* raw notes sounding together with it for at least 20 ms.
    polyphony: int
    #: ``1.0`` when it is the highest note of its raw stack, else ``0.0``.
    top_voice: float
    #: ``1.0`` when another raw attack within half a unit forms a chord interval.
    attack_harmony: float
    #: raw model velocity.
    velocity: float
    #: MIDI pitch.
    pitch: float
    #: closeness of the raw attack to the nearest beat, ``1`` on it and ``0`` between.
    metrical_position: float


class RawFeatureIndex:
    """The weighted split's features, measured once on the notes as transcribed.

    Built at the very start of :func:`humanize`, before MERGE folds a fragment into
    its neighbour, before LEGATO carries a tail and before MIN_DUR stretches a short
    note.  Every later step keeps the :class:`~sunomidi_stemscribe.transcription.NoteEvent`
    objects it edits, so the index finds a surviving note by identity and hands back
    the values it had on the raw text.

    A note that MERGE folded into another leaves its identity behind: the surviving
    note inherits the features of the **longest** member of its merge group, because
    the longest fragment is the one that carries the musical meaning of the press
    (a 600 ms held note with a 40 ms artefact glued to its end is still that held
    note, not the artefact).
    """

    __slots__ = (
        "bpm",
        "overlap_min_s",
        "harmony_s",
        "_rows",
        "_origins",
        "_stacks",
        "_polyphony_by_stem",
        "_spans_by_stem",
    )

    def __init__(
        self,
        notes: Sequence[NoteEvent],
        *,
        bpm: float,
        settings: HumanizeSettings,
        stems: Sequence[str] | None = None,
    ) -> None:
        self.bpm = float(bpm)
        self.overlap_min_s = settings.split_overlap_min_s
        self.harmony_s = settings.split_harmony_s(bpm)
        self._rows: dict[int, RawNoteFeatures] = {}
        self._origins: dict[int, list[NoteEvent]] = {}
        self._stacks: dict[int, tuple[tuple[float, ...], tuple[int, ...]]] = {}
        self._polyphony_by_stem: dict[str, list[int]] = {}
        self._spans_by_stem: dict[str, list[tuple[float, float]]] = {}

        grouped: dict[str, list[NoteEvent]] = {}
        for note in notes:
            if note.rejected:
                continue
            if stems is not None and note.stem not in stems:
                continue
            grouped.setdefault(note.stem, []).append(note)

        for stem, group in sorted(grouped.items()):
            ordered = sorted(group, key=lambda item: item.start)
            others, neighbours = _overlap_neighbours(ordered, self.overlap_min_s)
            tops = top_voice_flags(ordered, neighbours)
            harmony = _harmonic_attacks(ordered, self.harmony_s)
            metre = _metrical_positions(ordered, self.bpm)
            # The bass is one line by definition: nothing sounds under it, so it can
            # never be a melody over an accompaniment and its top-voice vote is 0.
            is_bass = stem == "bass"
            self._polyphony_by_stem[stem] = list(others)
            self._spans_by_stem[stem] = [(note.start, note.end) for note in ordered]
            for index, note in enumerate(ordered):
                family = (index, *neighbours[index])
                self._stacks[id(note)] = (
                    tuple(sorted(float(ordered[position].pitch) for position in family)),
                    tuple(sorted(id(ordered[position]) for position in family)),
                )
                self._rows[id(note)] = RawNoteFeatures(
                    duration=note.duration,
                    polyphony=others[index],
                    top_voice=0.0 if is_bass else tops[index],
                    attack_harmony=harmony[index],
                    velocity=float(note.velocity),
                    pitch=float(note.pitch),
                    metrical_position=metre[index],
                )
                self._origins[id(note)] = [note]

    def merge(self, keeper: NoteEvent, folded: NoteEvent) -> None:
        """Record that MERGE folded ``folded`` into ``keeper`` (one press, one row)."""
        sources = self._origins.get(id(keeper))
        if sources is None:
            sources = [keeper]
            self._origins[id(keeper)] = sources
        sources.extend(self._origins.pop(id(folded), [folded]))

    def row(self, note: NoteEvent) -> RawNoteFeatures | None:
        """The raw features of ``note`` itself, or ``None`` when it was not indexed."""
        return self._rows.get(id(note))

    def row_for(self, note: NoteEvent) -> RawNoteFeatures:
        """The raw features a surviving note is clustered by.

        Its own row, unless MERGE folded other fragments into it: then the row of the
        longest member of the merge group, as :class:`RawFeatureIndex` explains.  A
        note the index never saw (a caller that built the index on a different list)
        is described by its current values, which is the honest fallback.
        """
        members = self._origins.get(id(note))
        if not members:
            return self._describe(note)
        best: RawNoteFeatures | None = None
        best_duration = -1.0
        for member in members:
            row = self._rows.get(id(member))
            if row is None:
                continue
            if row.duration > best_duration + 1e-12:
                best, best_duration = row, row.duration
        return best if best is not None else self._describe(note)

    def stack(self, note: NoteEvent) -> tuple[tuple[float, ...], tuple[int, ...]] | None:
        """Pitches and identities of the raw stack ``note`` sounded in, if indexed."""
        return self._stacks.get(id(note))

    def mean_polyphony(self, stem: str) -> float:
        """Mean number of *other* raw voices over every raw note of ``stem``."""
        return _mean(self._polyphony_by_stem.get(stem, []))

    def sounding_voices(self, stem: str) -> float:
        """How many of the stem's raw notes sound together while the stem sounds.

        The sweep integrates the number of notes sounding at every instant and
        divides by the time the stem is not silent — a line with rests is one voice
        while it plays, not a fraction of one.  This is the physical check behind
        "a hand takes four": the mean per-note overlap counts a long note against
        every attack under it, while this number is how thick the part is on the ear.
        """
        spans = self._spans_by_stem.get(stem)
        if not spans:
            return 0.0
        edges: list[tuple[float, int]] = []
        for start, end in spans:
            edges.append((start, 1))
            edges.append((end, -1))
        edges.sort()
        area = 0.0
        sounding = 0.0
        current = 0
        previous: float | None = None
        for moment, delta in edges:
            if previous is not None and current > 0:
                stretch = moment - previous
                area += stretch * current
                sounding += stretch
            current += delta
            previous = moment
        return area / sounding if sounding > 1e-9 else 0.0

    @staticmethod
    def _describe(note: NoteEvent) -> RawNoteFeatures:
        """A row built from the note as it stands — the fallback for an unindexed note."""
        return RawNoteFeatures(
            duration=note.duration,
            polyphony=0,
            top_voice=0.0,
            attack_harmony=0.0,
            velocity=float(note.velocity),
            pitch=float(note.pitch),
            metrical_position=0.0,
        )



def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated ``q``-th percentile of ``values`` (``q`` in ``0..100``).

    Pure Python on purpose: the stage runs on a few thousand notes and must not pull
    numpy (or sklearn) into the import path of a module the CLI loads at start-up.
    """
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100.0
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    share = position - low
    return ordered[low] * (1.0 - share) + ordered[high] * share


def _normalise_percentiles(values: Sequence[float]) -> list[float]:
    """Map ``values`` onto ``0..1`` with the stem's p10 and p90, clamped.

    Kept for the diagnostics that still want a set-relative view. **Not** used by the
    split any more: normalising on the current note set means one extra long note
    rescales the whole feature matrix and flips a stable ``k`` into another one — that
    is exactly how the same song got ``k = 2`` in one build and ``k = 3`` in another.

    A degenerate feature (every note identical) carries no information, so it maps
    to ``0.5`` instead of dividing by zero; a constant feature shifts every score by
    the same amount and cannot change the clustering.
    """
    if not values:
        return []
    low = _percentile(values, 10.0)
    high = _percentile(values, 90.0)
    if high - low <= 1e-12:
        return [0.5] * len(values)
    return [min(1.0, max(0.0, (float(value) - low) / (high - low))) for value in values]


#: Half-range of the log2 duration axis, in beats: from a quarter of a beat to four.
#: Fixed on purpose — the transform must not move when the note set changes.
DURATION_LOG2_LIMIT: Final[float] = 2.0
#: Half-range of the register axis, in semitones from the stem's median pitch.
REGISTER_SEMITONES_LIMIT: Final[float] = 24.0
#: Half-range of the velocity axis, in robust sigmas (IQR / 1.349).
VELOCITY_SIGMA_LIMIT: Final[float] = 3.0


def _clamp_unit(value: float) -> float:
    """Squash ``-1..1`` onto ``0..1``, clamping the ends."""
    return 0.5 + 0.5 * max(-1.0, min(1.0, value))


def _duration_feature(seconds: float, beat_period: float) -> float:
    """Length relative to the beat on a log2 axis, ``0..1``.

    ``1/4`` beat maps to ``0``, the beat itself to ``0.5``, four beats to ``1``. The
    anchor is the beat, so the axis means the same thing in every song and does not
    depend on which notes the transcription happened to return.
    """
    if beat_period <= 0.0 or seconds <= 0.0:
        return 0.5
    ratio = math.log2(seconds / beat_period)
    return _clamp_unit(ratio / DURATION_LOG2_LIMIT)


def _register_feature(semitones_from_median: float) -> float:
    """Pitch distance from the stem's median on a fixed semitone axis, ``0..1``."""
    return _clamp_unit(semitones_from_median / REGISTER_SEMITONES_LIMIT)


def _velocity_feature(value: float, median: float, sigma: float) -> float:
    """Loudness as a robust z-score, ``0..1``, clamped at three sigmas.

    ``sigma`` comes from the IQR, so a handful of extra notes move it by a hair —
    unlike min/max, which one outlier rewrites completely.
    """
    if sigma <= 1e-9:
        return 0.5
    return _clamp_unit((value - median) / (VELOCITY_SIGMA_LIMIT * sigma))


def _mean(values: Sequence[float]) -> float:
    """Arithmetic mean; ``0.0`` for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def _overlap_neighbours(
    notes: Sequence[NoteEvent], minimum_s: float
) -> tuple[list[int], list[list[int]]]:
    """Overlap counts and neighbour indices, both in the order of ``notes``.

    A pair overlaps when the shared stretch is at least ``minimum_s``:
    ``other.start < note.end - minimum_s`` and ``other.end > note.start +
    minimum_s``.  The 20 ms floor is what separates a chord from a line: a note that
    ends exactly where the next begins (a butt joint) shares no stretch and is not
    a chord, while a rolled chord under a pedal keeps all its notes sounding at
    once and scores high.
    """
    ordered = sorted(notes, key=lambda item: (item.start, item.end))
    counts = [0] * len(ordered)
    neighbours: list[list[int]] = [[] for _ in ordered]
    for index, note in enumerate(ordered):
        for other_index in range(index + 1, len(ordered)):
            other = ordered[other_index]
            if other.start >= note.end - minimum_s:
                break
            if other.end > note.start + minimum_s:
                counts[index] += 1
                counts[other_index] += 1
                neighbours[index].append(other_index)
                neighbours[other_index].append(index)
    order = {id(note): index for index, note in enumerate(ordered)}
    return (
        [counts[order[id(note)]] for note in notes],
        [neighbours[order[id(note)]] for note in notes],
    )


def overlap_polyphony(notes: Sequence[NoteEvent], minimum_s: float = 0.020) -> list[int]:
    """Number of *other* notes of the stem that sound together with each note.

    This is the owner's replacement for "attacks within ±window": a piano roll, a
    guitar arpeggio and a drum roll spread their attacks over 30–150 ms and would
    look like a melody to an attack-based test, but their notes overlap.  Nothing
    here depends on the tempo.  Returned in the order of ``notes``; rejected notes
    must not be passed in.
    """
    return _overlap_neighbours(notes, minimum_s)[0]


def _harmonic_attacks(notes: Sequence[NoteEvent], window_s: float) -> list[float]:
    """``1.0`` when another attack within ``window_s`` forms a chord interval.

    The auxiliary vote of the weighted model: two notes that start close together
    *and* whose pitches are a third, a fifth, an octave (or a compound of those)
    apart read as one chord, even if a pedal let their attacks drift apart.  A
    melody that steps by a scale tone, or two notes a beat apart, gets ``0.0``.
    """
    ordered = sorted(notes, key=lambda item: item.start)
    starts = [note.start for note in ordered]
    flags: list[float] = []
    for note in ordered:
        low = bisect_left(starts, note.start - window_s)
        high = bisect_right(starts, note.start + window_s)
        flag = 0.0
        for other in ordered[low:high]:
            if other is not note and abs(other.pitch - note.pitch) in HARMONIC_INTERVALS:
                flag = 1.0
                break
        flags.append(flag)
    order = {id(note): index for index, note in enumerate(ordered)}
    return [flags[order[id(note)]] for note in notes]


def _distance_squared(left: Sequence[float], right: Sequence[float]) -> float:
    """Squared Euclidean distance of two equal-length feature vectors."""
    return sum((a - b) ** 2 for a, b in zip(left, right))


def _nearest_vector(vector: Sequence[float], centres: Sequence[Sequence[float]]) -> int:
    """Index of the nearest centroid; a tie goes to the lower one (deterministic)."""
    best = 0
    best_distance = _distance_squared(vector, centres[0])
    for index in range(1, len(centres)):
        distance = _distance_squared(vector, centres[index])
        if distance < best_distance - 1e-15:
            best = index
            best_distance = distance
    return best


def _mean_vector(rows: Sequence[Sequence[float]]) -> list[float]:
    """Component-wise mean of feature vectors; zeros for an empty sequence."""
    if not rows:
        return []
    return [_mean([row[index] for row in rows]) for index in range(len(rows[0]))]


def kmeans_vectors(
    vectors: Sequence[Sequence[float]], k: int, *, max_iterations: int = 100
) -> tuple[list[int], list[list[float]]]:
    """Deterministic k-means in the weighted feature space.

    Initialisation: **farthest-point seeding** — the first centre is the point
    farthest from the mean of the stem, every next one is the point farthest from the
    centres already chosen.  It is deterministic (no random seed) and spreads the
    centres over the whole feature space, so a k = 3 fit cannot spend its third centre
    on cutting the longest cluster in half while the lead line sits untouched — which
    is exactly what duration-quantile seeding did on the owner's song (the third
    cluster came back as two halves of the pad, both 1.2 s long, and the short high
    lead line stayed inside ``chords``).

    Lloyd iterations move each centroid to the component-wise mean; centroids are kept
    sorted by duration and the labels are relabelled with them for a stable, diffable
    sidecar.  The iteration count is fixed (100) so two runs cannot diverge by stopping
    at different points; the arithmetic is a few million operations on a stem of a
    thousand notes.
    """
    count = len(vectors)
    if count == 0:
        return [], []
    if k <= 1 or count <= 1:
        return [0] * count, [_mean_vector(vectors)]
    mean = _mean_vector(vectors)
    first = max(range(count), key=lambda index: (_distance_squared(vectors[index], mean), -index))
    centres = [list(vectors[first])]
    while len(centres) < k:
        farthest = None
        farthest_distance = -1.0
        for index in range(count):
            distance = min(_distance_squared(vectors[index], centre) for centre in centres)
            if distance > farthest_distance + 1e-15:
                farthest, farthest_distance = index, distance
        if farthest is None:  # все точки совпали с центрами
            farthest = 0
        centres.append(list(vectors[farthest]))
    labels = [0] * count
    for _ in range(max_iterations):
        new_labels = [_nearest_vector(vector, centres) for vector in vectors]
        new_centres: list[list[float]] = []
        for index in range(k):
            members = [
                vector for vector, label in zip(vectors, new_labels) if label == index
            ]
            new_centres.append(_mean_vector(members) if members else list(centres[index]))
        sorted_order = sorted(
            range(k), key=lambda index: (new_centres[index][0], tuple(new_centres[index]))
        )
        remap = {old: new for new, old in enumerate(sorted_order)}
        centres = [new_centres[old] for old in sorted_order]
        labels = [remap[label] for label in new_labels]
    return labels, centres


def _choose_clusters(
    vectors: Sequence[Sequence[float]], settings: HumanizeSettings
) -> tuple[list[int], list[list[float]], str, list[dict[str, Any]]]:
    """Pick the largest k whose clusters are actually heard as different parts.

    A cluster is added only when the fit earns it: the closest two centroids must be
    at least :attr:`~sunomidi_stemscribe.config.HumanizeSettings.split_gap_min` (0.15) apart
    **in Euclidean distance of the weighted feature space**, and every cluster must
    own at least :attr:`~sunomidi_stemscribe.config.HumanizeSettings.split_group_share_min`
    (8 %) of the notes.  Otherwise the smaller k stays — down to one track, which is
    the answer for a stem whose feature vectors form one blob.  The third return value
    explains a k = 1 decision for the sidecar and the report; the fourth records the
    gap and share of every k tried, so the sidecar shows *why* a larger k was refused.
    """
    count = len(vectors)
    if count < 3:
        return [0] * count, [_mean_vector(vectors)], "нот меньше 3", []
    if settings.split_max_groups <= 1:
        return [0] * count, [_mean_vector(vectors)], "k ограничено 1", []
    labels = [0] * count
    centres = [_mean_vector(vectors)]
    reason = "разброс мал"
    candidates: list[dict[str, Any]] = []
    for k in range(2, settings.split_max_groups + 1):
        candidate_labels, candidate_centres = kmeans_vectors(vectors, k)
        sizes = [candidate_labels.count(index) for index in range(k)]
        share = min(sizes) / count
        gap = min(
            math.sqrt(_distance_squared(candidate_centres[left], candidate_centres[right]))
            for left in range(k)
            for right in range(left + 1, k)
        )
        accepted = share >= settings.split_group_share_min - 1e-12 and gap >= (
            settings.split_gap_min - 1e-12
        )
        candidates.append(
            {
                "k": k,
                "gap": round(gap, 3),
                "min_share": round(share, 3),
                "accepted": accepted,
            }
        )
        if share < settings.split_group_share_min - 1e-12:
            reason = (
                f"доля кластера {share:.0%} < {settings.split_group_share_min:.0%}"
            )
            break
        if gap < settings.split_gap_min - 1e-12:
            reason = f"зазор между центроидами {gap:.2f} < {settings.split_gap_min:.2f}"
            break
        labels, centres = candidate_labels, candidate_centres
    if len(centres) > 1:
        reason = ""
    return labels, centres, reason, candidates


def _overload_stats(
    counts: Sequence[int], stacks: Sequence[tuple[float, ...]]
) -> dict[str, Any]:
    """Notes whose raw moment holds five or more voices, and the spread of that stack.

    A hand takes at most four notes; five sounding together is two sources — two
    hands on different parts, a guitar over a keyboard.  The register spread of the
    stack (max pitch − min pitch, semitones) says whether it is one wide chord or two
    instruments: a wide spread is the signature of two sources and is the case that
    can earn a third track at k = 3.  ``counts`` are *other* notes on the raw text, so
    a stack of ``count + 1`` voices is overloaded when ``count >= 4``.
    """
    overloaded = [index for index, count in enumerate(counts) if count >= 4]
    spreads = [max(stacks[index]) - min(stacks[index]) for index in overloaded]
    return {
        "notes": len(overloaded),
        "share": round(len(overloaded) / len(counts), 3) if counts else 0.0,
        "stacks": len({stacks[index] for index in overloaded}),
        "spreads": spreads,
    }


def _metrical_positions(notes: Sequence[NoteEvent], bpm: float) -> list[float]:
    """Closeness of every attack to the nearest beat, ``1`` on it and ``0`` between.

    ``1 - distance_to_nearest_beat / half_beat``: the owner's metrical feature.  No
    time signature is needed — the strong beat is the nearest beat of the tracked
    tempo, and a note halfway between two beats is the least metrical.  The feature
    separates a downbeat pad from a syncopated line that shares its lengths.
    """
    beat = 60.0 / float(bpm) if bpm and bpm > 0 else 0.5
    half = beat / 2.0
    positions: list[float] = []
    for note in notes:
        phase = note.start % beat
        distance = min(phase, beat - phase)
        positions.append(max(0.0, min(1.0, 1.0 - distance / half)))
    return positions


def _cluster_kind(duration: float, top_voice: float, register: float) -> str:
    """Name one cluster from its duration, top-voice and register centroids.

    * ``lead`` — the upper voice of the stacks, on the high side of the register:
      the melody or the counter-melody (the owner's rule);
    * ``pad`` — long and *not* the upper voice: a held chord, a pad, an underlay;
    * ``chords`` — everything else: a comped figure that is neither the line nor a
      long body.
    """
    if top_voice >= 0.50 and register >= 0.50:
        return "lead"
    if duration >= 0.50 and top_voice < 0.50:
        return "pad"
    return "chords"


def _pair_kinds(
    duration: Sequence[float], top_voice: Sequence[float], register: Sequence[float]
) -> list[str]:
    """Name a two-cluster stem by the axis that actually separates the pair.

    With k = 2 the two centroids are told apart either by length (a body against a
    figure) or by the top-voice vote (a line against an accompaniment), and the
    larger gap decides which reading is honest: ``pad``/``chords`` in the first case,
    ``lead``/``chords`` — or ``lead``/``pad`` when the other one is long too — in the
    second.
    """
    top_gap = abs(top_voice[0] - top_voice[1])
    length_gap = abs(duration[0] - duration[1])
    if length_gap >= top_gap:
        pad = 0 if duration[0] > duration[1] else 1
        return ["pad" if index == pad else "chords" for index in (0, 1)]
    lead = 0 if top_voice[0] > top_voice[1] else 1
    other = 1 - lead
    second = "pad" if duration[other] >= 0.50 else "chords"
    return [("lead" if index == lead else second) for index in (0, 1)]


def cluster_kinds(centroids: Sequence[Sequence[float]]) -> list[str]:
    """Unique automatic names of the clusters, read from their seven-feature centroids.

    ``centroids`` are in :data:`SPLIT_FEATURES` order and normalised ``0..1``, so the
    axes are read by :data:`FEATURE_INDEX` and not by position.  Names are assigned,
    not classified one by one: the most **line-like** cluster becomes ``lead``
    (upper voice of its stacks, high register, short), the longest cluster that is
    *not* the upper voice becomes ``pad``, and whatever is left is ``chords``.

    Assigning beats classifying because two clusters can both look like a line: on the
    owner's song the upper notes of a 1.2 s chord stack carry the same ``top_voice``
    vote as the short high melody, and a per-cluster rule named *both* ``lead`` — the
    tie-break then handed the name to the long cluster and the melody was exported as
    ``chords``.  The score below keeps ``lead`` for the cluster that is actually a
    line: register beats length, so the short high part wins.

    The order of the returned names matches ``centroids``.
    """
    count = len(centroids)
    if count == 1:
        return ["single"]
    duration = [float(c[FEATURE_INDEX["duration"]]) for c in centroids]
    top_voice = [float(c[FEATURE_INDEX["top_voice"]]) for c in centroids]
    register = [float(c[FEATURE_INDEX["register"]]) for c in centroids]

    if count == 2:
        kinds = [
            _cluster_kind(duration[index], top_voice[index], register[index])
            for index in range(count)
        ]
        return kinds if kinds[0] != kinds[1] else _pair_kinds(duration, top_voice, register)

    # Line-like: the upper voice of its stacks, weighted by how high it sits and how
    # short it is — a long upper voice is a chord tone, a short high one is a melody.
    lead_score = [
        (top_voice[index] * (1.0 + register[index]) - 0.5 * duration[index])
        if top_voice[index] >= 0.5
        else float("-inf")
        for index in range(count)
    ]
    named = ["chords"] * count
    taken: set[int] = set()
    lead = max(range(count), key=lambda index: (lead_score[index], -index))
    if lead_score[lead] > 0.0:
        named[lead] = "lead"
        taken.add(lead)
    # Body: a long cluster that is not the line.
    body_score = [
        duration[index] * (1.0 - top_voice[index]) if index not in taken else float("-inf")
        for index in range(count)
    ]
    body = max(range(count), key=lambda index: (body_score[index], -index))
    if body_score[body] > 0.0:
        named[body] = "pad"
    return named


#: A split is only re-fitted under perturbation when the stem carries at least this many
#: notes: below it the perturbation itself is one note and the verdict is noise.
SPLIT_STABILITY_MIN_NOTES: Final[int] = 60


def _role_stability(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    kinds: Sequence[str],
    settings: HumanizeSettings,
    clusters: int,
) -> dict[str, Any]:
    """How much of the split survives a small perturbation of the note set.

    Two builds of the same song never agree note for note (268 against 274 in the case
    that started this): a decoder or an inference path differs by a few hundredths and
    a handful of notes appear or vanish. A split that only exists for one exact set is
    not a split, it is a coin flip — so the same clustering is repeated on perturbed
    sets and the share of notes that keep their role is measured.

    Perturbations are the ones the transcription actually produces: a few percent of the
    *weakest* notes (the shortest and the quietest — the ones a decoder disagreement
    adds or drops) are removed, and every feature is jittered by a hundredth of its
    axis. Seeds are fixed, so the verdict is reproducible.
    """
    count = len(rows)
    # На сорока нотах сама оценка — шум: возмущение в 3 % там это одна нота, и доля
    # переехавших ролей ничего не говорит о треке. Гейт включается на реальных стемах.
    if clusters < 2 or count < SPLIT_STABILITY_MIN_NOTES or settings.split_stability_runs <= 0:
        return {"runs": 0, "role_flip_share": 0.0, "roles_lost": []}
    drop = max(1, round(0.03 * count))
    flips = 0
    compared = 0
    lost: set[str] = set()
    for seed in range(settings.split_stability_runs):
        rng = random.Random(seed)
        weakest = sorted(range(count), key=lambda index: (rows[index][0], rows[index][4], index))
        pool = weakest[: max(drop * 4, drop)]
        removed = set(rng.sample(pool, min(drop, len(pool))))
        kept = [index for index in range(count) if index not in removed]
        perturbed = [
            [value + rng.uniform(-0.01, 0.01) for value in rows[index]] for index in kept
        ]
        new_labels, _ = kmeans_vectors(perturbed, clusters)
        members = [
            [position for position, label in enumerate(new_labels) if label == cluster]
            for cluster in range(clusters)
        ]
        new_centres = [
            _mean_vector([perturbed[position] for position in group])
            if group
            else [0.0] * len(SPLIT_FEATURES)
            for group in members
        ]
        new_kinds = cluster_kinds(new_centres)
        for position, index in enumerate(kept):
            compared += 1
            if new_kinds[new_labels[position]] != kinds[labels[index]]:
                flips += 1
        lost |= set(kinds) - set(new_kinds)
    return {
        "runs": settings.split_stability_runs,
        "role_flip_share": round(flips / compared, 3) if compared else 0.0,
        "roles_lost": sorted(lost),
    }


def notes_fingerprint(notes: Sequence[NoteEvent]) -> str:
    """Short stable hash of the notes a split saw: stem, pitch, start, end, velocity.

    Two runs of the same song that produce the same fingerprint must produce the same
    tracks — that is the check the owner asked for after the same file came back as
    ``k = 2`` in one build and ``k = 3`` in another. Rounding to milliseconds keeps the
    hash stable against float noise far below anything the transcription can resolve.
    """
    digest = hashlib.sha256()
    for note in sorted(notes, key=lambda item: (item.stem, item.start, item.pitch, item.velocity)):
        digest.update(
            f"{note.stem}|{note.pitch}|{round(note.start * 1000)}|"
            f"{round(note.end * 1000)}|{note.velocity}\n".encode()
        )
    return digest.hexdigest()[:16]


def split_by_weights(
    notes: Sequence[NoteEvent],
    *,
    bpm: float,
    settings: HumanizeSettings,
    stems: Sequence[str] | None = None,
    features: RawFeatureIndex | None = None,
) -> SplitReport:
    """Divide every selected stem by k-means in a seven-feature weighted space.

    The features are read from ``features`` — the :class:`RawFeatureIndex` the
    pipeline built on the **raw** notes — and never from the note objects: by the time
    the split runs, MERGE has folded fragments into presses, LEGATO has carried tails
    and MIN_DUR has stretched short notes, so a note's current length says how long it
    is *heard*, not how many fingers held it.  Read on the stretched lengths, a padded
    tail made a single line look like a thirteen-voice chord; a hand takes four.  A
    direct call without an index builds one from ``notes`` as they stand.

    Each accepted note gets seven features, every one normalised to ``0..1`` inside
    its own stem:

    * **duration** — ``(raw duration - p10) / (p90 - p10)``.  The owner's physical
      argument: a pad, an underlay, a held chord cannot play fast.
    * **top voice** — ``1`` when the note is the highest of every raw note it sounds
      together with, else ``0``; always ``0`` for the bass.  The owner's rule: the
      upper note of a stack is the melody or the counter-melody, the notes below it
      are the accompaniment.  This is the axis that lets ``.lead`` exist at all —
      ``other`` holds almost no single notes (1 and 7 of 843), so a line has to be
      recognised *inside* a stack, not by standing alone.
    * **polyphony by overlap** — how many *other* raw notes sound together with it for
      at least 20 ms, normalised on a **four-voice** chord: 1 voice → 0, 4 voices (3
      others) → 1, and 5+ voices stay at 1.  The corrected chord test: a rolled chord
      or an arpeggio has staggered attacks but overlapping notes, and the count does
      not depend on the tempo.
    * **attack harmony** — 1 when another attack within half a unit (≈78 ms at
      96.77 BPM) is a chord interval away (3, 4, 5, 7, 8, 9, 12, 14, 15, 16
      semitones).
    * **velocity relative** — ``(velocity - stem median) / IQR``, then mapped onto
      ``0..1`` by the stem's percentiles.
    * **register** — pitch relative to the stem's median, mapped the same way.
    * **metrical position** — ``1 - distance_to_nearest_beat / half_beat``: a note on
      the beat gets 1, a note halfway between two beats gets 0.

    The seven features are multiplied by the config weights (the scale of each axis,
    sum 1.0) and the weighted vectors are clustered by :func:`kmeans_vectors` for
    k = 1, 2, 3; the largest k that passes :func:`_choose_clusters` is used.  Clusters
    are **named from their centroids**, not from a rank: high top voice on a high
    register is ``.lead``, a long cluster that is not the line is ``.pad``, the rest is
    ``.chords``; k = 2 is named by the axis that separates the two.  The weighted sum of
    the same features is kept only as a diagnostic ``score`` column in the sidecar.

    ``stems`` limits the work to those stems; ``None`` touches every accepted note.
    """
    weights = settings.split_weights
    harmony_s = settings.split_harmony_s(bpm)
    beat_period = 60.0 / bpm if bpm > 0 else 0.5
    report = SplitReport(
        mode="weights",
        harmony_ms=_ms(harmony_s),
        weights=weights.as_dict(),
        basis=SPLIT_BASIS_RAW,
        feature_version=SPLIT_FEATURE_VERSION,
        gap_min=settings.split_gap_min,
        group_share_min=settings.split_group_share_min,
    )
    index = (
        features
        if features is not None
        else RawFeatureIndex(notes, bpm=bpm, settings=settings, stems=stems)
    )
    scale = [getattr(weights, name) for name in SPLIT_FEATURES]
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault(note.stem, []).append(note)

    histogram: dict[int, int] = {}
    voice_samples: list[int] = []
    overlap_samples: list[int] = []
    overload_notes = 0
    overload_stacks = 0
    overload_spreads: list[float] = []
    for stem, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda item: item.start)
        raw = [index.row_for(note) for note in ordered]
        durations = [row.duration for row in raw]
        velocities = [row.velocity for row in raw]
        pitches = [row.pitch for row in raw]
        polyphony = [row.polyphony for row in raw]
        # The owner's physical cap: a hand takes four notes, so a fifth sounding note
        # is two sources and the voice count stops at 4 (the feature is normalised on
        # the same four: 1 voice -> 0, 4 voices -> 1).
        voices = [min(4, count + 1) for count in polyphony]
        stacks = [
            stack[0] if stack is not None else (row.pitch,)
            for stack, row in zip((index.stack(note) for note in ordered), raw)
        ]

        velocity_median = median(velocities)
        iqr = _percentile(velocities, 75.0) - _percentile(velocities, 25.0)
        velocity_sigma = iqr / 1.349 if iqr > 1e-9 else 0.0
        pitch_median = median(pitches)
        register_raw = [value - pitch_median for value in pitches]

        # Fixed transforms: every axis is anchored to something that does not move when
        # the note set changes (the beat, a semitone, a robust sigma). Normalising on
        # the current set instead is what made one extra note flip k = 2 into k = 3
        # between two builds of the same song.
        duration_feature = [_duration_feature(value, beat_period) for value in durations]
        velocity_feature = [
            _velocity_feature(value, velocity_median, velocity_sigma) for value in velocities
        ]
        register_feature = [_register_feature(value) for value in register_raw]
        # The same cap as ``voices``, as the 0..1 feature: 1 voice (no other note) -> 0,
        # 4 voices (3 others) -> 1, and a pile of 5+ raw notes sounding together does
        # not push the axis past 1.
        polyphony_feature = [min(1.0, count / 3.0) for count in polyphony]
        top_feature = [row.top_voice for row in raw]
        harmony_feature = [row.attack_harmony for row in raw]
        metre_feature = [row.metrical_position for row in raw]
        rows = [
            [
                duration_feature[index_of_note],
                top_feature[index_of_note],
                polyphony_feature[index_of_note],
                harmony_feature[index_of_note],
                velocity_feature[index_of_note],
                register_feature[index_of_note],
                metre_feature[index_of_note],
            ]
            for index_of_note in range(len(ordered))
        ]
        # The weights are contributions to d², so an axis is scaled by sqrt(w). A plain
        # Euclidean k-means on w·x would square them instead: duration (0.30) and
        # top_voice (0.25) alone would own 76 % of the distance and the 0.05 features
        # would vanish.
        vectors = [
            [math.sqrt(scale[position]) * value for position, value in enumerate(row)]
            for row in rows
        ]

        labels, centroids, reason, candidates = _choose_clusters(vectors, settings)
        report.notes_hash = notes_fingerprint(ordered)
        report.features[stem] = [
            {
                "pitch": note.pitch,
                "start_s": round(note.start, 3),
                "duration_ms": round((note.end - note.start) * 1000, 1),
                "velocity": note.velocity,
                **{
                    name: round(row[position], 4)
                    for position, name in enumerate(SPLIT_FEATURES)
                },
            }
            for note, row in zip(ordered, rows)
        ]
        clusters = len(centroids)
        members_by_cluster = [
            [index for index, label in enumerate(labels) if label == index_of_cluster]
            for index_of_cluster in range(clusters)
        ]
        normalised = [
            _mean_vector([rows[index] for index in members])
            if members
            else [0.0] * len(SPLIT_FEATURES)
            for members in members_by_cluster
        ]
        kinds = cluster_kinds(normalised)
        stability = _role_stability(rows, labels, kinds, settings, clusters)
        if clusters > 1 and stability["role_flip_share"] > 1.0 - settings.split_stability_min:
            # Неустойчивое разбиение не отдаём как уверенный результат: смешать соло с
            # аккордами молча хуже, чем оставить одну дорожку и сказать об этом.
            report.warnings.append(
                f"{stem}: разбиение неустойчиво — роли меняются у "
                f"{stability['role_flip_share']:.0%} нот при возмущении набора, "
                f"оставлена одна дорожка"
            )
            labels = [0] * len(labels)
            centroids = [_mean_vector(vectors)]
            clusters = 1
            members_by_cluster = [list(range(len(labels)))]
            normalised = [_mean_vector(rows)]
            kinds = ["single"]
        report.stability[stem] = stability
        # Diagnostic only: the weighted sum of the same seven features, never the base
        # of the split.  It lets the owner compare a cluster with the old score model.
        scores = [
            sum(scale[position] * value for position, value in enumerate(row))
            for row in rows
        ]

        cluster_rows: list[dict[str, Any]] = []
        for index_of_cluster, members in enumerate(members_by_cluster):
            kind = kinds[index_of_cluster]
            name = stem if clusters == 1 else f"{stem}.{kind}"
            cluster_rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "count": len(members),
                    "centroid": {
                        feature: round(normalised[index_of_cluster][position], 3)
                        for position, feature in enumerate(SPLIT_FEATURES)
                    },
                    "mean": {
                        "duration_ms": round(
                            _mean([durations[index] for index in members]) * 1000.0, 1
                        ),
                        "top_voice": round(
                            _mean([top_feature[index] for index in members]), 2
                        ),
                        "voices": round(
                            _mean([voices[index] for index in members]), 2
                        ),
                        "polyphony": round(
                            _mean([polyphony[index] for index in members]), 2
                        ),
                        "attack_harmony": round(
                            normalised[index_of_cluster][
                                FEATURE_INDEX["attack_harmony"]
                            ],
                            2,
                        ),
                        "velocity": round(
                            _mean([velocities[index] for index in members]), 1
                        ),
                        "register": round(
                            _mean([pitches[index] for index in members]), 1
                        ),
                        "metrical_position": round(
                            normalised[index_of_cluster][
                                FEATURE_INDEX["metrical_position"]
                            ],
                            2,
                        ),
                        "score": round(
                            _mean([scores[index] for index in members]), 3
                        ),
                    },
                }
            )
            if clusters > 1:
                report.tracks[name] = len(members)

        if clusters > 1:
            for note, label in zip(ordered, labels):
                note.stem = f"{stem}.{kinds[label]}"
            report.applied = True

        voice_samples.extend(voices)
        overlap_samples.extend(polyphony)
        for count in polyphony:
            histogram[count] = histogram.get(count, 0) + 1
        overload = _overload_stats(polyphony, stacks)
        overload_notes += overload["notes"]
        overload_stacks += overload["stacks"]
        overload_spreads.extend(overload["spreads"])
        report.stems[stem] = {
            "notes": len(ordered),
            "attack_rate": round(attack_density(ordered), 2),
            # ``mean_voices`` is the playable number (cap 4, the owner's hand);
            # ``mean_polyphony`` is the uncapped count of other notes under the note
            # (the same field the pre-29.12 report had), and ``sounding_voices`` is
            # how thick the stem is at an average moment of the raw timeline.
            "mean_voices": round(_mean(voices), 2),
            "mean_polyphony": round(_mean(polyphony), 2),
            "mean_top_voice": round(_mean(top_feature), 2),
            "sounding_voices": round(index.sounding_voices(stem), 2),
            "k": clusters,
            "reason": reason,
            "score": {
                "min": round(min(scores), 3) if scores else 0.0,
                "mean": round(_mean(scores), 3),
                "max": round(max(scores), 3) if scores else 0.0,
            },
            "clusters": cluster_rows,
            "k_candidates": candidates,
            "overload": {key: value for key, value in overload.items() if key != "spreads"},
        }

    if histogram:
        total = sum(histogram.values())
        singles = histogram.get(0, 0)
        report.polyphony = {
            "single": singles,
            "two_plus": total - singles,
            "share_two_plus": round((total - singles) / total, 3),
            # The playable average (cap 4) and the uncapped per-note count of other
            # notes under the note — the number the pre-29.12 report printed.
            "mean_voices": round(_mean(voice_samples), 2),
            "mean_polyphony": round(_mean(overlap_samples), 2),
            "by_count": {str(count): histogram[count] for count in sorted(histogram)},
            "overload": {
                "notes": overload_notes,
                "share": round(overload_notes / total, 3) if total else 0.0,
                "stacks": overload_stacks,
                "register_spread_semitones": {
                    "mean": round(_mean(overload_spreads), 2),
                    "p90": round(_percentile(overload_spreads, 90.0), 2),
                    "max": round(max(overload_spreads), 2) if overload_spreads else 0.0,
                },
            },
        }
    return report


def _split_stems(
    notes: Sequence[NoteEvent],
    thresholds: Thresholds,
    config: HumanizeSettings,
    melodic: Sequence[str],
    features: RawFeatureIndex | None = None,
    median_s: Mapping[str, float] | None = None,
) -> SplitReport:
    """Run the requested split base on the stems that need it, or say why not.

    The stage divides **dense melodic stems**: ``bass`` is one line by definition
    (M4 already forces one note at a time) and the kit has no second part to give, so
    both are left whole.  Under the two model bases a melodic stem that attacks no
    faster than ``config.split_min_attack_rate`` times a second is a solo line as it
    stands — a sparse stem is not divided by them, because the owner's own test is
    density and dividing a sparse part would tear a phrase, not an accompaniment.

    Three bases: ``--split-basis weights`` (the score model of
    :func:`split_by_weights`, which reads ``features`` — the index of the raw notes),
    ``--split-basis median`` (exactly two tracks at the stem's own median length,
    :func:`split_by_median`, reading the medians the caller measured before the
    short-note sweep in ``median_s``) and, for compatibility, ``--split-duration``
    with its length threshold (:func:`split_by_duration`).  A stem the weighted model
    cannot separate stays whole (k = 1) and keeps its name.

    The median base is deliberately **not** gated by attack density: it is not a model
    that can tear a phrase, it is the owner's own two-way rule ("длинные ноты" against
    "короткие"), and he asked for exactly two tracks of ``other`` whatever its
    density.  A half with nothing in it keeps the stem whole (see
    :func:`split_by_median`).
    """
    if config.split_basis == "off" and config.split_duration_s(thresholds.bpm) is None:
        return SplitReport(mode="off")

    rates: dict[str, float] = {}
    gated: list[str] = []
    every: list[str] = []
    for stem in melodic:
        if stem in PERCUSSION_STEMS or stem == "bass":
            continue
        if _is_split_track(stem):
            continue
        group = [note for note in notes if not note.rejected and note.stem == stem]
        if not group:
            continue
        rate = attack_density(group)
        rates[stem] = rate
        every.append(stem)
        if rate > config.split_min_attack_rate:
            gated.append(stem)
    candidates = every if config.split_basis == "median" else gated

    if config.split_basis == "median":
        report = split_by_median(
            notes,
            bpm=thresholds.bpm,
            settings=config,
            thresholds=median_s,
            stems=candidates,
        )
        if not candidates:
            report.warnings.append(
                "делить по медианной длине нечего: нет мелодического стема с нотами "
                "(перкуссия и bass не делятся)"
            )
        return report

    if config.split_basis == "weights":
        report = split_by_weights(
            notes,
            bpm=thresholds.bpm,
            settings=config,
            stems=candidates,
            features=features,
        )
        if not candidates:
            report.warnings.append(_no_candidates_warning(config, rates))
        return report

    threshold = config.split_duration_s(thresholds.bpm)
    assert threshold is not None  # checked above, but keep the type checker honest
    mode = config.split_duration_name(thresholds.bpm)
    report = split_by_duration(
        notes,
        threshold,
        stems=candidates,
        chord_window_s=config.split_chord_window_s,
    )
    report.mode = mode
    report.threshold_ms = _ms(threshold)
    if not candidates:
        report.warnings.append(_no_candidates_warning(config, rates))
    return report


def _no_candidates_warning(
    config: HumanizeSettings, rates: dict[str, float]
) -> str:
    """The sidecar line for a run where no melodic stem is dense enough to divide."""
    return (
        "делить нечего: нет мелодического стема плотнее "
        f"{config.split_min_attack_rate:g} атак/с (плотность: "
        + (", ".join(f"{stem} {rate:.1f}" for stem, rate in sorted(rates.items())) or "—")
        + ")"
    )


def _is_split_track(name: str) -> bool:
    """Whether ``name`` is already a track of a split stem (``.acc``/``.pad``/...)."""
    _, dot, suffix = name.rpartition(".")
    if not dot:
        return False
    return f".{suffix}" in (
        SPLIT_SUFFIX_ACC,
        SPLIT_SUFFIX_LEAD,
        SPLIT_KIND_PAD,
        SPLIT_KIND_CHORDS,
        SPLIT_SUFFIX_LONG,
        SPLIT_SUFFIX_SHORT,
        SPLIT_SUFFIX_RHYTHM,
    )


# --- per-stem policies ----------------------------------------------------------


@dataclass(slots=True)
class StemPlan:
    """One pass of the stage: the stems that share **one** set of effective settings.

    A plan is a *group*, not a stem.  ``other`` and ``pad`` resolve to the same
    ``strict`` policy and therefore run in one pass, so the stage makes one call per
    distinct configuration instead of one per stem; the plans of a run always own
    disjoint stem lists, which is what lets the per-stem counters be summed afterwards
    without double counting.

    ``label`` is the policy that applied (``None`` when the run has no policies),
    ``config`` the :class:`HumanizeSettings` the steps of this pass must use and
    ``thresholds`` the milliseconds those settings resolve to at this tempo — the two
    of them are the whole difference between "other" and "guitar".
    """

    #: policy label (``strict``, ``soft``, ``bass``, ``none``) or ``None`` without policies.
    label: str | None
    #: melodic stems this pass owns; disjoint from every other plan of the run.
    stems: list[str]
    #: effective settings of the pass: the global tree with the policy applied.
    config: HumanizeSettings
    #: the same settings resolved to milliseconds at the tempo of the run.
    thresholds: Thresholds
    #: knobs a command-line flag kept out of the policy's reach.
    overridden_fields: tuple[str, ...] = ()


def stem_plans(
    stems: Sequence[str],
    bpm: float,
    config: HumanizeSettings,
    policies: StemPolicySettings | None = None,
    *,
    quantize: str | None = None,
) -> list[StemPlan]:
    """Group the melodic stems by the effective settings of their policy.

    Without a policy table (or with ``--stem-policies off``) the answer is one plan
    holding every stem and the global settings — exactly the stage before the table
    existed, which is what makes the flag a switch and not a second code path.  With
    the table on, the stems are grouped by the four knobs a policy may set
    (:data:`~sunomidi_stemscribe.config.STEM_POLICY_FIELDS`), so two stems described the same
    way share a pass and two stems described differently do not.

    The plan's thresholds are resolved **from its own settings**, not from the global
    ones: ``strict`` hears the sixteenth twice as wide (k = 2.0) and its merge window,
    minimum note, legato tail and short-note threshold must follow, or the policy
    would only rename a mode without changing a single millisecond.
    """
    if policies is None or not policies.enabled:
        return [
            StemPlan(
                None,
                list(stems),
                config,
                thresholds_for(
                    bpm, config, quantize=quantize, drop_short=config.drop_short
                ),
            )
        ]
    groups: dict[tuple[Any, ...], list[str]] = {}
    resolved: dict[str, StemResolution] = {}
    for stem in stems:
        resolution = policies.resolve(stem, config)
        resolved[stem] = resolution
        settings = resolution.settings
        key = (
            settings.play_speed,
            settings.drop_short,
            settings.key_filter,
            settings.split_basis,
        )
        groups.setdefault(key, []).append(stem)
    plans: list[StemPlan] = []
    for group in groups.values():
        resolution = resolved[group[0]]
        plans.append(
            StemPlan(
                resolution.policy,
                list(group),
                resolution.settings,
                thresholds_for(
                    bpm,
                    resolution.settings,
                    quantize=quantize,
                    drop_short=resolution.settings.drop_short,
                ),
                resolution.overridden_fields,
            )
        )
    return plans


def _merge_counts(left: MergeCounts, right: MergeCounts) -> MergeCounts:
    """Sum two merge reports, whose stems are disjoint."""
    return MergeCounts(
        merged_velocity=_add_counts(left.merged_velocity, right.merged_velocity),
        merged_gap=_add_counts(left.merged_gap, right.merged_gap),
        merged_motor=_add_counts(left.merged_motor, right.merged_motor),
        kept_repeat=_add_counts(left.kept_repeat, right.kept_repeat),
        kept_gap=_add_counts(left.kept_gap, right.kept_gap),
        kept_tremolo=_add_counts(left.kept_tremolo, right.kept_tremolo),
        gap_normalized=_add_counts(left.gap_normalized, right.gap_normalized),
    )


def _merge_key_reports(reports: Sequence[KeyFilterReport]) -> KeyFilterReport:
    """Join the key-filter reports of the plans into one block of the sidecar.

    One policy can ask for ``strict`` while another asks for ``off``, and the
    sidecar must say both: ``mode`` becomes ``strict+off`` when the plans disagree,
    and the per-stem counts and the list of dropped notes are simply concatenated
    (the plans own disjoint stems).
    """
    reports = list(reports)
    if not reports:
        return KeyFilterReport()
    if len(reports) == 1:
        return reports[0]
    # ``off`` plans add nothing to the name: a stem the table leaves alone is not
    # one more filter mode, it is the absence of one.
    modes = sorted({report.mode for report in reports if report.mode != "off"}) or ["off"]
    merged = KeyFilterReport(mode="+".join(modes))
    for report in reports:
        if report.applied:
            merged.applied = True
            merged.tonic = merged.tonic or report.tonic
            merged.key_mode = merged.key_mode or report.key_mode
            merged.confidence = merged.confidence or report.confidence
            merged.scale = merged.scale or report.scale
        merged.removed.extend(report.removed)
        merged.per_stem = _add_counts(merged.per_stem, report.per_stem)
        merged.warning = merged.warning or report.warning
    return merged


def _merge_drop_reports(reports: Sequence[DropShortReport]) -> DropShortReport:
    """Join the short-note sweep reports of the plans into one ``drop_short`` block."""
    reports = list(reports)
    if not reports:
        return DropShortReport()
    if len(reports) == 1:
        return reports[0]
    modes = sorted({report.mode for report in reports if report.mode != "off"}) or ["off"]
    merged = DropShortReport(mode="+".join(modes))
    measured = [report.threshold_ms for report in reports if report.threshold_ms is not None]
    # The plans may sweep at different lines; the block names the widest one, because
    # that is the longest note the stage deleted, and ``stem_policies`` carries the
    # exact threshold of every stem.
    merged.threshold_ms = max(measured) if measured else None
    for report in reports:
        merged.applied = merged.applied or report.applied
        if merged.chord_window_ms is None:
            merged.chord_window_ms = report.chord_window_ms
        merged.removed.extend(report.removed)
        merged.per_stem = _add_counts(merged.per_stem, report.per_stem)
        merged.kept_tremolo = _add_counts(merged.kept_tremolo, report.kept_tremolo)
        merged.kept_chord = _add_counts(merged.kept_chord, report.kept_chord)
    return merged


def _merge_split_reports(reports: Sequence[SplitReport]) -> SplitReport:
    """Join the split reports of the plans into one ``split`` block."""
    reports = [report for report in reports if report.mode != "off"]
    if not reports:
        return SplitReport(mode="off")
    if len(reports) == 1:
        return reports[0]
    weighted = [report for report in reports if report.mode == "weights"]
    base = weighted[0] if weighted else reports[0]
    modes = sorted({report.mode for report in reports})
    merged = SplitReport(
        mode="+".join(modes) if len(modes) > 1 else base.mode,
        threshold_ms=base.threshold_ms,
        harmony_ms=base.harmony_ms,
        basis=base.basis,
        weights=base.weights,
        polyphony=base.polyphony,
    )
    for report in reports:
        merged.applied = merged.applied or report.applied
        merged.stems.update(report.stems)
        merged.tracks.update(report.tracks)
        merged.acc += report.acc
        merged.lead += report.lead
        merged.chords += report.chords
        merged.would_tear += report.would_tear
        merged.warnings.extend(report.warnings)
        if merged.threshold_ms is None:
            merged.threshold_ms = report.threshold_ms
    return merged


# --- orchestration --------------------------------------------------------------


@dataclass(slots=True)
class HumanizeStats:
    """Everything the stage did, per stem and in total (``humanize.json``)."""

    bpm: float
    thresholds: dict[str, Any] = field(default_factory=dict)
    reference_stem: str | None = None
    #: the chosen ``--preset`` and what it meant; see
    #: :func:`sunomidi_stemscribe.config.preset_block`.  Empty for a bare
    #: :class:`HumanizeSettings` call: a direct call has no preset to name.
    preset: dict[str, Any] = field(default_factory=dict)
    #: stem -> counters, offsets and role; see :meth:`as_dict`.
    stems: dict[str, dict[str, Any]] = field(default_factory=dict)
    totals: dict[str, Any] = field(default_factory=dict)
    #: what the vibrato pass did; see :class:`VibratoReport`.
    vibrato: dict[str, Any] = field(default_factory=dict)
    #: what the key filter did; see :class:`KeyFilterReport`.
    key_filter: dict[str, Any] = field(default_factory=dict)
    #: what the register filter did — notes impossible on the instrument; see
    #: :class:`PitchRangeReport`.
    pitch_range: dict[str, Any] = field(default_factory=dict)
    #: what the short-note sweep did; see :class:`DropShortReport`.
    drop_short: dict[str, Any] = field(default_factory=dict)
    #: what the percussion mode did; see :class:`PercussionQuantizeReport`.
    percussion_quantize: dict[str, Any] = field(default_factory=dict)
    #: the profile of the hands and the milliseconds it produced; see
    #: :func:`_play_speed_block`.
    play_speed: dict[str, Any] = field(default_factory=dict)
    #: what ``--split-duration`` did: mode, threshold and the two note counts; see
    #: :class:`SplitReport`.
    split: dict[str, Any] = field(default_factory=dict)
    #: what the vertical split of a guitar stem did: the windows, the two tracks and
    #: the notes the long top voice moved; see :class:`SimultaneitySplitReport`.
    guitar_split: dict[str, Any] = field(default_factory=dict)
    #: stems that never reached this stage — vocals by design, an empty stem the
    #: gate caught — as ``{stem: {reason, rms_db?, peak?}}``.  Written here so the
    #: stage's own sidecar explains why a track the owner expected is missing.
    skipped: dict[str, Any] = field(default_factory=dict)
    #: per-stem policies: the switch, the fields a flag locked and, for every stem
    #: that reached the stage, the settings that actually applied to it; see
    #: :func:`stem_policy_block`.
    stem_policies: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Payload of ``humanize.json``: thresholds, per-stem work, totals."""
        return {
            "milestone": "M5.5",
            "profile": "amateur+",
            "preset": self.preset,
            "play_speed": self.play_speed,
            "bpm": round(self.bpm, 3),
            "thresholds": self.thresholds,
            "reference_stem": self.reference_stem,
            "stem_policies": self.stem_policies,
            "stems": self.stems,
            "totals": self.totals,
            "acceptance": self.acceptance(),
            "vibrato": self.vibrato,
            "key_filter": self.key_filter,
            "pitch_range": self.pitch_range,
            "drop_short": self.drop_short,
            "percussion_quantize": self.percussion_quantize,
            "split": self.split,
            "guitar_split": self.guitar_split,
            "skipped_stems": self.skipped,
            "warnings": self.warnings,
        }

    def acceptance(self) -> dict[str, Any]:
        """The two criteria of the brief, measured on the exported text.

        Both are computed over the **melodic** stems: a hi-hat is 40 ms long by
        nature and a drum pattern has no "notes to hold", so judging percussion by
        a sixteenth-note floor would always fail.  Their numbers stay in ``stems``.

        "Short" is counted twice, because the two numbers answer different questions.
        ``short_notes_share`` is the raw share below the run's short-note line (the
        sixteenth, or a ``fast`` profile's own minimum) — the number the owner reads
        as "нот короче 1/16".  ``short_notes_without_room_share`` is the share of
        notes that are short although the stem left a whole minimum of room: that is
        the only short note the stage failed to fix, because a note whose next attack
        is closer than the minimum is a fast passage and is kept on purpose.  The
        gate uses the second number; the raw sixteenth share of the song is reported
        as ``short_notes_share_of_sixteenth`` so profiles and tracks can be compared
        by one yardstick.
        """
        torn = float(self.totals.get("torn_share_after", 0.0))
        short = float(self.totals.get("short_without_room_share", 0.0))
        return {
            "torn_pairs_share": round(torn, 4),
            "torn_pairs_limit": 0.05,
            "short_notes_share": round(float(self.totals.get("short_share_after", 0.0)), 4),
            "short_notes_threshold_ms": self.totals.get("short_threshold_ms"),
            "short_notes_share_of_sixteenth": round(
                float(self.totals.get("short_share_of_sixteenth", 0.0)), 4
            ),
            "short_notes_without_room": self.totals.get("short_without_room", 0),
            "short_notes_without_room_share": round(short, 4),
            "short_notes_judged_by": "short_notes_without_room_share",
            "short_notes_limit": 0.10,
            "passed": torn < 0.05 and short < 0.10,
        }

    def summary_line(self) -> str:
        """One Russian line for the CLI."""
        totals = self.totals
        return (
            f"нормализация (любитель+{self._play_speed_suffix()}): склеено "
            f"{totals.get('merged', 0)} "
            f"(velocity {totals.get('merged_velocity', 0)}, "
            f"зазор {totals.get('merged_gap', 0)}, "
            f"моторика {totals.get('merged_motor', 0)}), "
            f"тремоло сохранено {totals.get('kept_tremolo', 0)}, "
            f"legato {totals.get('legato', 0)}, MIN_DUR {totals.get('extended', 0)}, "
            f"удалено {totals.get('deleted', 0)}, к сетке {totals.get('quantized', 0)}; "
            f"рваных пар {totals.get('torn_share_before', 0.0) * 100.0:.1f}% → "
            f"{totals.get('torn_share_after', 0.0) * 100.0:.1f}%, "
            f"короче нормы {totals.get('short_share_before', 0.0) * 100.0:.1f}% → "
            f"{totals.get('short_share_after', 0.0) * 100.0:.1f}% "
            f"(короче 1/16 — {totals.get('short_share_of_sixteenth', 0.0) * 100.0:.1f}%); "
            f"нот {totals.get('notes_before', 0)} → {totals.get('notes_after', 0)}"
            + self._key_line()
            + self._pitch_range_line()
            + self._drop_short_line()
            + self._percussion_line()
            + self._split_line()
            + self._guitar_split_line()
            + self._preset_line()
            + self._stem_policy_line()
        )

    def _guitar_split_line(self) -> str:
        """The vertical-split part of the summary: nothing when no guitar asked for it."""
        block = self.guitar_split
        if not block or not block.get("enabled"):
            return ""
        if not block.get("applied"):
            return "; гитара по вертикали не делилась: стем остался одной дорожкой"
        return (
            f"; гитара двумя дорожками по вертикали (перекрытие + длины ±"
            f"{float(block.get('duration_tolerance') or 0.0) * 100.0:.0f} %, сглаживание ±"
            f"{float(block.get('smooth_ms') or 0.0):.0f} мс): ритм "
            f"{int(block.get('rhythm') or 0)}, соло {int(block.get('lead') or 0)}, "
            f"верхний голос перенесён {int(block.get('top_voice_moved') or 0)}"
        )

    def _preset_line(self) -> str:
        """The preset part of the summary: said only when it changed something."""
        block = self.preset
        name = block.get("name")
        if not block or name in (None, "full", ""):
            return ""
        if name == "two":
            return (
                "; пресет two: other двумя дорожками по медианной длине "
                "(long/short), обе — самый строгий фильтр; guitar строже и двумя "
                "источниками по вертикали (rhythm/lead)"
            )
        return (
            f"; пресет {name}: деление выключено у всех стемов "
            f"(политики на стем включены)"
        )

    def _stem_policy_line(self) -> str:
        """The per-stem policy part of the summary: nothing when the table is off."""
        block = self.stem_policies
        if not block or not block.get("enabled"):
            return ""
        rows = block.get("stems") or {}
        parts = []
        for stem, row in sorted(rows.items()):
            if not row.get("applied"):
                continue
            parts.append(
                f"{stem} {row.get('policy')} (×{float(row.get('play_speed_k') or 1.0):.2f}"
                f", {row.get('drop_short')}, лад {row.get('key_filter')}"
                + (f", деление {row.get('split_basis')}" if row.get("split_basis") not in (None, "off") else "")
                + ")"
            )
        if not parts:
            return "; политики стемов: ни одна не изменила настроек"
        line = "; политики стемов: " + ", ".join(parts)
        locked = block.get("overridden_fields") or []
        if locked:
            line += " (поля из флагов: " + ", ".join(locked) + ")"
        return line

    def _play_speed_suffix(self) -> str:
        """``", профиль slow ×1.25"`` when a profile is set, nothing otherwise."""
        block = self.play_speed
        if not block:
            return ""
        name = block.get("profile")
        k = block.get("k")
        if name is None or k is None:
            return ""
        return f", профиль {name} ×{float(k):.2f}"

    def _percussion_line(self) -> str:
        """The percussion part of the summary: nothing when there is no kit."""
        block = self.percussion_quantize
        if not block:
            return ""
        mode = block.get("mode")
        families = block.get("families") or {}
        hihat = families.get("hihat") or {}
        if not any(int(family.get("hits") or 0) for family in families.values()):
            return ""
        if not block.get("applied"):
            return f"; перкуссия ({mode}) не квантовалась"
        hats = int(hihat.get("hits") or 0)
        moved = int(hihat.get("quantized") or 0)
        kick = families.get("kick_snare") or {}
        offset = block.get("hihat_offset_ms")
        offset_text = "—" if offset is None else f"{float(offset):+.1f} мс"
        return (
            f"; перкуссия ({mode}): бочка/снейр к сетке "
            f"{int(kick.get('quantized') or 0)} из {int(kick.get('hits') or 0)}, "
            f"хэт/тарелки оставлены {hats - moved} из {hats} ударов, "
            f"медиана {offset_text} от сетки"
        )

    def _split_line(self) -> str:
        """The split part of the summary: nothing when no base is on."""
        block = self.split
        if not block or block.get("mode") in (None, "off"):
            return ""
        if not block.get("applied"):
            if block.get("mode") == "weights":
                return "; деление по весам (k=1) не применялось"
            if block.get("mode") == "median":
                return "; деление по медианной длине не применялось"
            return f"; деление по длине ({block.get('mode')}) не применялось"
        if block.get("mode") == "median":
            tracks = block.get("tracks") or {}
            parts = ", ".join(f"{name} {count}" for name, count in sorted(tracks.items()))
            return (
                f"; деление по медианной длине (порог "
                f"{block.get('threshold_ms')} мс): {parts}"
            )
        if block.get("mode") == "weights":
            tracks = block.get("tracks") or {}
            harmony = block.get("harmony_ms")
            harmony_text = "—" if harmony is None else f"{float(harmony):.0f} мс"
            parts = ", ".join(f"{name} {count}" for name, count in sorted(tracks.items()))
            return f"; деление по весам (гармония ±{harmony_text}): {parts}"
        chords = block.get("chords") or {}
        torn = int(chords.get("torn_without_grouping") or 0)
        line = (
            f"; деление по длине ({block.get('mode')}, порог "
            f"{block.get('threshold_ms')} мс): аккомпанемент "
            f"{block.get('acc', 0)}, мелодия {block.get('lead', 0)}"
        )
        if torn:
            line += f", аккордов сохранено целиком {torn}"
        return line

    def _key_line(self) -> str:
        """The key-filter part of the summary: nothing when the filter is off."""
        block = self.key_filter
        if not block or block.get("mode") in (None, "off"):
            return ""
        if not block.get("applied"):
            return f"; фильтр по ладу ({block.get('mode')}) не применялся"
        return (
            f"; вне лада убрано {block.get('removed_total', 0)} "
            f"({block.get('mode')}, {block.get('tonic')} {block.get('key_mode')})"
        )

    def _pitch_range_line(self) -> str:
        """The register part of the summary: nothing when nothing was cut."""
        block = self.pitch_range
        if not block or not block.get("enabled"):
            return ""
        if not block.get("removed_total"):
            return "; вне диапазона инструмента ничего не убрано"
        per_stem = ", ".join(
            f"{stem} {count}" for stem, count in sorted((block.get("per_stem") or {}).items())
        )
        return (
            f"; вне диапазона инструмента убрано {block.get('removed_total', 0)}"
            + (f" ({per_stem})" if per_stem else "")
        )

    def _drop_short_line(self) -> str:
        """The short-note sweep part of the summary: nothing in ``off``."""
        block = self.drop_short
        if not block or block.get("mode") in (None, "off"):
            return ""
        if not block.get("applied"):
            return f"; короткие ноты ({block.get('mode')}) не удалялись"
        threshold = block.get("threshold_ms")
        threshold_text = "—" if threshold is None else f"{float(threshold):.0f} мс"
        line = (
            f"; короткие ({block.get('mode')}, до {threshold_text}) удалено "
            f"{block.get('removed_total', 0)}"
        )
        per_stem = block.get("per_stem") or {}
        if per_stem:
            line += " (" + ", ".join(
                f"{stem} {count}" for stem, count in sorted(per_stem.items())
            ) + ")"
        kept = int(sum((block.get("kept_tremolo") or {}).values())) + int(
            sum((block.get("kept_chord") or {}).values())
        )
        if kept:
            line += f", сохранено приёмов {kept}"
        return line


def humanize(
    notes: Sequence[NoteEvent],
    *,
    bpm: float = 0.0,
    analysis: AnalysisResult | None = None,
    settings: Settings | HumanizeSettings | None = None,
    quantize: str | None = None,
    quantize_percussion: str | None = None,
    drop_short: str | None = None,
    skipped: Mapping[str, Any] | None = None,
    progress: Any = None,
) -> HumanizeStats:
    """Clean the note text up so the MIDI sounds played instead of transcribed.

    Runs REGISTER → MERGE → MIN_GAP+MOTOR → KEY FILTER → DEBRIS → LEGATO → MIN_DUR →
    ALIGN → QUANTIZE → LEGATO-TOUCH → DROP-SHORT → SPLIT over ``notes`` in place.  The
    order is the contract the module docstring explains: a harmonic of the instrument
    is cut before it can vote in a merge, a fragment is merged before it can be
    judged too short, the motor ceiling is applied to every stem before any tail is
    carried, the touch-up pass comes last because only the grid move can re-open a
    joint, and the short-note sweep comes after all of them because it deletes what
    none of them could save.

    ``analysis`` supplies the beat grid; without it the two grid-dependent steps are
    skipped with a warning (a run without analysis still gets the note text
    repaired).  ``quantize`` overrides :attr:`HumanizeSettings.quantize` for one
    call — that is what the ``--quantize`` flag does; the default is ``1/16``.
    ``quantize_percussion`` overrides
    :attr:`HumanizeSettings.quantize_percussion` the same way — ``kick_snare`` by
    default, so the beat is snapped and the groove of the hats is kept.
    ``drop_short`` overrides :attr:`HumanizeSettings.drop_short` — ``safe`` by
    default, which deletes a melodic note still shorter than half a unit once every
    other rule had its chance to save it.

    ``settings`` may be the whole :class:`~sunomidi_stemscribe.config.Settings`, and then the
    per-stem policies of :class:`~sunomidi_stemscribe.config.StemPolicySettings` decide the
    profile of the hands, the key filter, the short-note sweep and the split base of
    **each instrument**: ``other`` and the pads get the strictest of everything,
    ``guitar`` and ``piano`` keep their ornaments, ``bass`` is slow but filtered
    strictly, and the kit runs with no policy at all.  The stems are grouped into
    plans (see :class:`StemPlan`) and every per-stem step runs once per plan; the
    effective settings of every stem land in the ``stem_policies`` block of the
    sidecar.  A bare :class:`HumanizeSettings` — a direct call, a test — carries no
    table and runs the whole song with one configuration, exactly as before.

    ``--preset`` is the run's shorthand for a *combination* of those knobs and lands
    in the ``preset`` block of the sidecar: ``simple`` pins the split base to ``off``
    for every stem (four tracks, the policies still on), ``two`` rebuilds two rows of
    the table — ``other`` divided into ``other.long``/``other.short`` by its median
    length and ``guitar`` one step stricter **and** divided into
    ``guitar.rhythm``/``guitar.lead`` by the vertical — for six tracks, and ``full``
    leaves the base to the table.  The stage itself never reads the preset: the
    settings it was handed already carry its effect, and the block only records the
    name.
    """
    config = _humanize_settings(settings)
    drop_mode = config.drop_short if drop_short is None else drop_short
    if drop_mode not in DROP_SHORT_MODES:
        expected = ", ".join(DROP_SHORT_MODES)
        raise ValueError(f"drop_short must be one of {expected}, got {drop_mode!r}")
    thresholds = thresholds_for(bpm, config, quantize=quantize, drop_short=drop_mode)
    mode = config.quantize if quantize is None else quantize
    percussion_mode = (
        config.quantize_percussion if quantize_percussion is None else quantize_percussion
    )
    if percussion_mode not in QUANTIZE_PERCUSSION_MODES:
        expected = ", ".join(QUANTIZE_PERCUSSION_MODES)
        raise ValueError(
            f"quantize_percussion must be one of {expected}, got {percussion_mode!r}"
        )
    grid = grid_times(
        analysis.beats if analysis is not None else (),
        config.align_grid,
        beat_period=thresholds.beat_s,
    )
    stats = HumanizeStats(bpm=thresholds.bpm, thresholds=thresholds.as_dict())
    stats.play_speed = _play_speed_block(thresholds, config)
    # The chosen preset belongs to the whole run, not to a stem: it is written to the
    # sidecar before anything else so the folder says why there are four tracks.
    if isinstance(settings, Settings):
        stats.preset = preset_block(settings.preset)
    # The stems that never reached this stage.  The empty ones also raise a
    # warning: an expected piano track that is missing is news, a vocal track
    # that was never planned is not.  The warnings are appended after ALIGN's,
    # which replace the list further down.
    stats.skipped = {stem: dict(entry) for stem, entry in (skipped or {}).items()}
    skipped_warnings = [
        f"стем {stem} пропущен: {entry.get('reason', '')}"
        for stem, entry in stats.skipped.items()
        if "rms_db" in entry
    ]

    melodic = sorted({note.stem for note in notes if note.stem not in PERCUSSION_STEMS})
    # Per-stem policies (``--stem-policies``, on by default): the table of
    # :data:`~sunomidi_stemscribe.config.DEFAULT_STEM_POLICIES` decides the profile of the
    # hands, the key filter, the short-note sweep and the split base of every stem,
    # so ``other`` runs with the strictest of everything while a guitar keeps its
    # ornaments.  The stems are grouped into plans — one per distinct combination —
    # and every per-stem step below runs once per plan.  A bare
    # :class:`HumanizeSettings` (a direct call, a test) carries no table and gets one
    # plan with the global settings.
    policies = settings.stem_policies if isinstance(settings, Settings) else None
    if policies is not None and drop_short is not None and drop_short not in policies.overrides:
        # A ``drop_short`` argument of this call is a flag of its own: it locks the
        # field against the table exactly like ``--drop-short`` does.
        policies = policies.with_overrides(*policies.overrides, "drop_short")
    plans = stem_plans(melodic, thresholds.bpm, config, policies, quantize=mode)
    floor = velocity_floor(notes, config.quiet_percentile, config)
    # "Short" is the song's sixteenth, unless the profile deliberately allows shorter
    # notes (``fast``): then its own minimum is the line, and the gate cannot fail the
    # profile by definition.  A slow profile never loosens it.
    short_threshold = min(thresholds.unit_s, thresholds.min_duration_s)
    before = _stem_snapshot(notes, grid, thresholds.unit_s, short_threshold)

    # 0. REGISTER — a note the instrument cannot physically play is not a note to
    #    clean up but a harmonic the model took for a fundamental: a guitar stem came
    #    back with F#2..E7 and 2637 Hz is beyond any fretboard.  It runs before MERGE
    #    so a phantom does not vote in a merge, a velocity median or the key filter,
    #    and before the "before" snapshot is compared with the "after" one — the owner
    #    sees how many of the 315 guitar notes were harmonics, which is the number he
    #    asked for.  No range on the stem (``other``, the kit, an unknown stem) means
    #    no cut: a synth layer can be anything.
    range_by_stem = pitch_ranges(policies, melodic)
    range_report = filter_by_pitch_range(notes, range_by_stem)
    if range_report.enabled:
        if range_report.removed:
            per_stem = ", ".join(
                f"{stem} {count}" for stem, count in sorted(range_report.per_stem.items())
            )
            _emit(
                progress,
                "нормализация: вне диапазона инструмента убрано "
                f"{range_report.removed_total} ({per_stem})",
            )
        else:
            _emit(
                progress,
                "нормализация: вне диапазона инструмента ничего не убрано",
            )

    # The weighted split's features are measured here, on the **raw** notes: from the
    # next line on, MERGE folds fragments, LEGATO carries tails and MIN_DUR stretches
    # short notes, and a stretched length is how one line came to look like a
    # thirteen-voice chord (a hand takes four).  The index keeps the values by note
    # identity and is handed to the split at the end of the stage.  It is built when
    # *any* plan asks for the weighted base — under the policies that is ``other``
    # alone, and the index is measured song-wide anyway.
    weighted = [plan for plan in plans if plan.config.split_basis == "weights"]
    features = (
        RawFeatureIndex(notes, bpm=thresholds.bpm, settings=weighted[0].config)
        if weighted
        else None
    )

    # 1. MERGE — velocity first, gap second, a chord decided as a body.
    if len(plans) == 1:
        _emit(
            progress,
            f"нормализация: MERGE до {thresholds.merge_gap_s * 1000.0:.0f} мс "
            f"(по velocity до {thresholds.merge_hard_gap_s * 1000.0:.0f} мс; "
            f"стемы: {', '.join(melodic) or '—'})",
        )
    else:
        _emit(
            progress,
            "нормализация: MERGE по политикам — "
            + "; ".join(
                f"{plan.label} ({', '.join(plan.stems)}) до "
                f"{plan.thresholds.merge_gap_s * 1000.0:.0f} мс"
                for plan in plans
            ),
        )
    merged = MergeCounts()
    for plan in plans:
        if not plan.stems:
            continue
        if not plan.config.merge_same_pitch:
            # Инструмент, у которого повтор одной ноты — приём (бас): MERGE не
            # трогает его вовсе. MIN_GAP и потолок моторики ниже всё равно
            # не дадут двум атакам слипнуться ближе, чем позволяет рука.
            _emit(progress, f"нормализация: MERGE пропущен для {', '.join(plan.stems)}")
            continue
        merged = _merge_counts(
            merged,
            merge_fragments(
                notes,
                gap_s=plan.thresholds.merge_gap_s,
                # Attacks are never pushed around here: the floor is enforced by the
                # hard MIN_GAP pass below (a hole under it is one attack, not a flam),
                # and every hole that survives is closed by carrying the tail, not by
                # delaying the next attack — the owner's first priority is that a note
                # starts in time.
                min_gap_s=0.0,
                max_gap_s=thresholds.merge_hard_gap_s,
                velocity_soft=thresholds.merge_velocity_soft,
                velocity_hard=thresholds.merge_velocity_hard,
                chord_window_s=thresholds.chord_window_s,
                stems=plan.stems,
                features=features,
            ),
        )

    # 2. MIN_GAP + MOTOR — the safety net of every stem: 1/32 of silence, and no
    #    repetition of one pitch faster than a hand, whatever the velocities say.
    _emit(
        progress,
        f"нормализация: MIN_GAP {thresholds.min_gap_s * 1000.0:.0f} мс, "
        f"моторика {thresholds.motor_floor_s * 1000.0:.0f} мс "
        f"(тремоло из {thresholds.tremolo_series}+ с шагом ±"
        f"{thresholds.tremolo_step_tolerance_s * 1000.0:.0f} мс — не трогаем)",
    )
    gap_pass = merge_fragments(
        notes,
        gap_s=thresholds.min_gap_s,
        motor_floor_s=thresholds.motor_floor_s,
        tremolo_series=thresholds.tremolo_series,
        tremolo_tolerance_s=thresholds.tremolo_step_tolerance_s,
        features=features,
    )

    # 3. VIBRATO — a semitone splinter inside a long note is one note, not two.
    #    Измерено на треке: гитарное вибрато качается на полтона, и basic-pitch
    #    выдаёт верхнюю половину качания отдельными короткими нотами в полутоне.
    #    Владелец слышит это как «ноты мимо лада» (7.48 и 7.68 в треке 3:14).
    vibrato_report = VibratoReport(ratio=config.vibrato_ratio,
                                   overlap_share=config.vibrato_overlap_share)
    for plan in plans:
        if not plan.stems or not plan.config.vibrato_filter:
            continue
        part = drop_vibrato_splinters(
            notes,
            ratio=config.vibrato_ratio,
            overlap_share=config.vibrato_overlap_share,
            max_short_s=config.vibrato_max_short_s,
            min_host_s=config.vibrato_min_host_s,
            min_delay_s=config.vibrato_min_delay_s,
            stems=plan.stems,
        )
        vibrato_report.removed.extend(part.removed)
        for stem, count in part.per_stem.items():
            vibrato_report.per_stem[stem] = vibrato_report.per_stem.get(stem, 0) + count
    if vibrato_report.removed_total:
        _emit(
            progress,
            f"нормализация: вибрато — убрано {vibrato_report.removed_total} осколков "
            f"(нота в полутоне внутри длинной)",
        )

    # 4. KEY FILTER — opt-in, against the tonality of the analysis.  It runs before
    #    MIN_DUR on purpose: "shorter than a unit" is measured on the note as it is
    #    transcribed, and after MIN_DUR no note is short any more.  Under the policies
    #    each plan filters with its own mode: ``strict`` for ``other`` and ``bass``,
    #    ``safe`` for the guitar and the piano — a melisma outside the scale stays.
    key_reports = [
        filter_by_key(
            notes,
            mode=plan.config.key_filter,
            unit_s=thresholds.unit_s,
            key=analysis.key if analysis is not None else None,
            confidence_min=config.key_confidence_min,
            long_note_s=config.key_filter_keep_long_s,
            stems=plan.stems,
        )
        for plan in plans
        if plan.stems
    ]
    key_report = _merge_key_reports(key_reports)
    if key_report.warning:
        _emit(progress, f"нормализация: {key_report.warning}")
    if key_report.applied:
        _emit(
            progress,
            f"нормализация: фильтр по ладу ({key_report.mode}, {key_report.tonic} "
            f"{key_report.key_mode}): вне лада убрано {len(key_report.removed)}"
            + (
                " (" + ", ".join(f"{stem} {count}" for stem, count in sorted(key_report.per_stem.items())) + ")"
                if key_report.per_stem
                else ""
            ),
        )

    # 4. DEBRIS — a short and quiet blip is not a note to carry; delete it before
    #    the legato pass would hold it until the next real attack.  In a dense part
    #    (>8 attacks/s) it must also be buried in a louder note within ±30 ms, so a
    #    quiet note of a real run survives.  "Short" is the plan's own minimum note:
    #    ``strict`` already lengthens to 250 ms, so a shorter blip there is debris.
    if len(plans) == 1:
        _emit(
            progress,
            f"нормализация: MIN_DUR {thresholds.min_duration_s * 1000.0:.0f} мс, "
            f"тише velocity {floor:.0f} — удаление "
            f"(плотнее {config.dense_attack_rate:.0f} атак/с — только забитые "
            f"в ±{config.dense_neighbour_window_s * 1000.0:.0f} мс)",
        )
    else:
        _emit(
            progress,
            "нормализация: MIN_DUR по политикам — "
            + "; ".join(
                f"{plan.label} ({', '.join(plan.stems)}) "
                f"{plan.thresholds.min_duration_s * 1000.0:.0f} мс"
                for plan in plans
            )
            + f", тише velocity {floor:.0f} — удаление",
        )
    deleted: dict[str, int] = {}
    for plan in plans:
        if not plan.stems:
            continue
        deleted = _add_counts(
            deleted,
            drop_quiet_debris(
                notes,
                min_duration_s=plan.thresholds.min_duration_s,
                quiet_velocity=floor,
                stems=plan.stems,
                dense_rate=config.dense_attack_rate,
                neighbour_window_s=config.dense_neighbour_window_s,
                density_window_s=config.dense_window_s,
            ),
        )

    # 5. LEGATO — carry a clipped tail to the next attack of its stem.
    if len(plans) == 1:
        _emit(
            progress,
            f"нормализация: LEGATO до {thresholds.legato_tail_s * 1000.0:.0f} мс "
            f"(хвост срезан ближе {thresholds.legato_trigger_s * 1000.0:.0f} мс до атаки)",
        )
    else:
        _emit(
            progress,
            "нормализация: LEGATO по политикам — "
            + "; ".join(
                f"{plan.label} ({', '.join(plan.stems)}) до "
                f"{plan.thresholds.legato_tail_s * 1000.0:.0f} мс"
                for plan in plans
            ),
        )
    legato: dict[str, int] = {}
    for plan in plans:
        if not plan.stems:
            continue
        legato = _add_counts(
            legato,
            extend_legato(
                notes,
                tail_s=plan.thresholds.legato_tail_s,
                trigger_s=plan.thresholds.legato_trigger_s,
                min_duration_s=plan.thresholds.min_duration_s,
                cap_s=plan.thresholds.min_duration_s,
                chord_window_s=thresholds.chord_window_s,
                stems=plan.stems,
            ),
        )

    # 6. MIN_DUR — what is still short after the merges and the legato is short,
    #    unless the next attack of the stem is already closer than the minimum: a
    #    fast run keeps the length the player gave it.
    extended: dict[str, int] = {}
    for plan in plans:
        if not plan.stems:
            continue
        grown, later_deleted = enforce_min_duration(
            notes,
            min_duration_s=plan.thresholds.min_duration_s,
            stems=plan.stems,
            chord_window_s=thresholds.chord_window_s,
        )
        extended = _add_counts(extended, grown)
        deleted = _add_counts(deleted, later_deleted)

    # 7. ALIGN — the stems to one offset, measured on the exported attacks.
    align = AlignReport()
    if config.align and grid:
        _emit(progress, "нормализация: ALIGN по сетке 1/16")
        align = align_stems(notes, grid, max_shift_s=config.align_max_shift_s)
        for warning in align.warnings:
            _emit(progress, f"нормализация: {warning}")
    elif config.align:
        align.warnings.append("сетка неизвестна (анализ не запускался) — ALIGN пропущен")

    # 8. QUANTIZE — on by default; the only step that may move an aligned attack.
    #    The kit is decided by ``percussion_mode``: a kick and a snare state the
    #    beat, a hat and a cymbal play around it, and snapping them is how the
    #    groove of the test recording was flattened (280 of 326 hits moved).
    quantized: dict[str, int] = {}
    percussion_hits = snapshot_percussion(notes, grid)
    if thresholds.quantize_step_s is not None:
        if not grid:
            align.warnings.append(
                "сетка неизвестна (анализ не запускался) — квантование пропущено"
            )
        else:
            _emit(
                progress,
                f"нормализация: квантование к сетке {mode} "
                f"(сдвиг не больше {thresholds.quantize_shift_s * 1000.0:.0f} мс; "
                f"перкуссия: {percussion_mode})",
            )
            quantized = quantize_notes(
                notes,
                grid,
                step_s=thresholds.quantize_step_s,
                max_share=config.quantize_max_share,
                percussion=percussion_mode,
            )
    percussion_report = measure_percussion_quantize(
        percussion_hits,
        grid,
        mode=percussion_mode,
        applied=thresholds.quantize_step_s is not None and bool(grid),
    )
    if percussion_report.hits.get("hihat"):
        _emit(
            progress,
            f"нормализация: перкуссия ({percussion_mode}) — хэт/тарелки "
            f"квантовано {percussion_report.quantized.get('hihat', 0)} из "
            f"{percussion_report.hits['hihat']}, медиана "
            f"{_ms(percussion_report.offset_after.get('hihat')) or 0.0:+.1f} мс от сетки",
        )

    # 9. LEGATO-TOUCH — the grid move must not leave a hole where a joint was.
    closed = close_short_gaps(
        notes,
        window_s=PAIR_WINDOW_S,
        tremolo_series=thresholds.tremolo_series,
        tremolo_tolerance_s=thresholds.tremolo_step_tolerance_s,
        stems=melodic,
    )

    # 9b. The median line of a ``--split-basis median`` stem is measured **here**: the
    #     notes have been merged, carried, stretched and put on the grid — that is the
    #     length the ear hears — but the short-note sweep below has not deleted anything
    #     yet.  Measured after the sweep, the median of a stem would rise with the
    #     number of stubs swept out of it and the two halves would no longer be halves.
    median_s: dict[str, float] = {}
    for plan in plans:
        if plan.config.split_basis != "median":
            continue
        for stem in plan.stems:
            group = [note for note in notes if not note.rejected and note.stem == stem]
            if group:
                median_s[stem] = float(median(note.duration for note in group))

    # 10. DROP-SHORT — the last word: a melodic note that is still shorter than the
    #     threshold after the merges, the legato and the stretch was not saved by any
    #     of them, and it is heard as a click.  Percussion is never touched (a hit is
    #     short by nature), a tremolo run and a chord are bodies and stay whole.
    #     Each plan sweeps with its own mode and its own threshold: ``strict`` on
    #     ``other`` deletes under a whole sixteenth, ``safe`` on the guitar and the
    #     bass under half of it, so a melisma of the guitar survives exactly where a
    #     pad fragment would not.
    drop_reports: list[DropShortReport] = []
    for plan in plans:
        if not plan.stems:
            continue
        if plan.thresholds.drop_short_s is None:
            drop_reports.append(DropShortReport(mode=plan.config.drop_short))
            continue
        chord_window = max(config.chord_window_s, thresholds.unit_s / 8.0)
        drop_reports.append(
            drop_short_notes(
                notes,
                mode=plan.config.drop_short,
                threshold_s=plan.thresholds.drop_short_s,
                # The vertical window of this rule is an eighth of a unit — wider than
                # the ±15 ms of the merge because a damped inner string of a strum can
                # start later than a strummed one, never narrower than the established
                # chord.
                chord_window_s=chord_window,
                tremolo_series=thresholds.tremolo_series,
                tremolo_tolerance_s=thresholds.tremolo_step_tolerance_s,
                stems=plan.stems,
            )
        )
    drop_report = _merge_drop_reports(drop_reports)
    if any(plan.thresholds.drop_short_s is not None for plan in plans):
        chord_window = max(config.chord_window_s, thresholds.unit_s / 8.0)
        if len(plans) == 1:
            threshold_text = f"{(plans[0].thresholds.drop_short_s or 0.0) * 1000.0:.0f}"
            _emit(
                progress,
                f"нормализация: короткие ноты ({plans[0].config.drop_short}) — удаление короче "
                f"{threshold_text} мс, кроме перкуссии, тремоло и "
                f"аккордов (окно {chord_window * 1000.0:.0f} мс)",
            )
        else:
            _emit(
                progress,
                "нормализация: короткие ноты по политикам — "
                + "; ".join(
                    f"{plan.label} ({', '.join(plan.stems)}) {plan.config.drop_short} до "
                    f"{(plan.thresholds.drop_short_s or 0.0) * 1000.0:.0f} мс"
                    for plan in plans
                    if plan.stems
                )
                + f", кроме перкуссии, тремоло и аккордов (окно {chord_window * 1000.0:.0f} мс)",
            )
        per_stem = ", ".join(
            f"{stem} {count}" for stem, count in sorted(drop_report.per_stem.items())
        )
        _emit(
            progress,
            f"нормализация: удалено коротких {drop_report.removed_total}"
            + (f" ({per_stem})" if per_stem else ""),
        )

    after = _stem_snapshot(notes, grid, thresholds.unit_s, short_threshold)
    stats.stem_policies = stem_policy_block(
        notes, config, policies, bpm=thresholds.bpm, quantize=mode
    )
    stats.vibrato = vibrato_report.as_dict()
    stats.key_filter = key_report.as_dict()
    stats.pitch_range = range_report.as_dict()
    stats.drop_short = drop_report.as_dict()
    stats.percussion_quantize = percussion_report.as_dict()
    stats.reference_stem = align.reference
    stats.warnings = list(align.warnings) + skipped_warnings
    if key_report.warning:
        stats.warnings.append(key_report.warning)
    stats.stems = _stem_rows(
        before,
        after,
        merge=merged,
        min_gap=gap_pass,
        legato=legato,
        closed=closed,
        extended=extended,
        deleted=deleted,
        dropped=drop_report.per_stem,
        quantized=quantized,
        align=align,
    )
    stats.totals = _totals(stats.stems)
    # What the owner sees as "notes shorter than 1/16": the song's sixteenth, not the
    # profile's minimum, so that two profiles can be compared by one yardstick.
    short_unit, total_unit = count_short_notes(
        [note for note in notes if not note.rejected and note.stem in melodic],
        thresholds.unit_s,
    )
    stats.totals["short_share_of_sixteenth"] = _share(short_unit, total_unit)
    stats.totals["short_threshold_ms"] = _ms(short_threshold)
    starved = count_short_without_room(
        [note for note in notes if not note.rejected and note.stem in melodic],
        thresholds.min_duration_s,
        chord_window_s=thresholds.chord_window_s,
    )
    stats.totals["short_without_room"] = starved
    stats.totals["short_without_room_share"] = _share(starved, total_unit)

    # 11. SPLIT — the last step, but its features were measured on the raw text (see
    #     ``features`` above): a legato tail or a play-speed stretch says how long a
    #     note is heard, not how many voices sounded.  Renaming the stem is all that
    #     happens (the notes keep their time and velocity), so ``off`` restores one
    #     track.  Each plan splits with its own base: the strict policy divides
    #     ``other`` by the weighted model — or by its median length under ``--preset
    #     two`` — and every other stem keeps the global answer.  The median base reads
    #     ``median_s``, measured before the sweep a few steps above.
    split_report = _merge_split_reports(
        [
            _split_stems(
                notes,
                plan.thresholds,
                plan.config,
                plan.stems,
                features=features,
                median_s=median_s,
            )
            for plan in plans
            if plan.stems
        ]
    )
    stats.split = split_report.as_dict()
    for warning in split_report.warnings:
        stats.warnings.append(warning)
        _emit(progress, f"нормализация: {warning}")
    if split_report.applied:
        if split_report.mode == "weights":
            tracks = ", ".join(
                f"{name} {count}" for name, count in sorted(split_report.tracks.items())
            )
            _emit(
                progress,
                f"нормализация: деление по весам (гармония ±"
                f"{split_report.harmony_ms or 0.0:.0f} мс) — {tracks}",
            )
        elif split_report.mode == "median":
            tracks = ", ".join(
                f"{name} {count}" for name, count in sorted(split_report.tracks.items())
            )
            _emit(
                progress,
                f"нормализация: деление по медианной длине (порог "
                f"{split_report.threshold_ms} мс) — {tracks}",
            )
        else:
            _emit(
                progress,
                f"нормализация: деление по длине ({split_report.mode}, порог "
                f"{split_report.threshold_ms} мс) — аккомпанемент {split_report.acc}, "
                f"мелодия {split_report.lead}; аккордов целиком "
                f"{split_report.would_tear} из {split_report.chords}",
            )
    # 12. SPLIT BY THE VERTICAL — the guitar stem of a real record holds two players:
    #     a rhythm guitar whose notes sound together and a solo whose notes sound
    #     alone.  "Together" is an overlap of the sounding intervals *and* comparable
    #     lengths — an arpeggio is a chord, a long melody note over short stabs is not.
    #     The row of the policy table decides *which* stem (``guitar`` under ``--preset
    #     two``; no other row asks), and the numbers come from
    #     :class:`~sunomidi_stemscribe.config.GuitarSplitSettings`.  Length never decides here —
    #     the median base above already divides by length and ``track2`` showed why it
    #     cannot tell a comped chord from a solo line.  Nothing is deleted, moved or
    #     stretched: the stem is only renamed, so a run that finds one source keeps the
    #     stem whole and says so.
    stack_stems = simultaneity_stems(policies, melodic)
    stack_report = (
        split_by_simultaneity(
            notes,
            settings=settings.guitar_split if isinstance(settings, Settings) else None,
            stems=stack_stems,
        )
        if stack_stems
        else SimultaneitySplitReport()
    )
    stats.guitar_split = stack_report.as_dict()
    for warning in stack_report.warnings:
        stats.warnings.append(warning)
        _emit(progress, f"нормализация: {warning}")
    if stack_report.applied:
        tracks = ", ".join(
            f"{name} {count}" for name, count in sorted(stack_report.tracks.items())
        )
        _emit(
            progress,
            "нормализация: деление по вертикали (перекрытие + длины ±"
            f"{(stack_report.duration_tolerance or 0.0) * 100.0:.0f} %, сглаживание ±"
            f"{stack_report.smooth_ms or 0.0:.0f} мс) — {tracks}, верхний голос "
            f"перенесён {stack_report.top_voice_moved}",
        )
    _emit(progress, stats.summary_line())
    return stats


def write_stats(stats: HumanizeStats, path: Path | str) -> Path:
    """Write ``humanize.json`` and return its path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(stats.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return target


# --- internals ------------------------------------------------------------------


def _play_speed_block(thresholds: Thresholds, config: HumanizeSettings) -> dict[str, Any]:
    """The chosen profile, its multiplier and the milliseconds it produced.

    Written into ``humanize.json`` so the owner can see *what* a profile changed
    without diffing two runs by ear: the four windows it scales, the ``normal``
    reference next to each of them, and the two physical constants it must leave
    alone.  ``profile`` is ``custom`` when the value was a raw number.
    """
    normal = replace(config, play_speed="normal")
    scaled = {
        "merge_gap": thresholds.merge_gap_s,
        "min_duration": thresholds.min_duration_s,
        "legato_trigger": thresholds.legato_trigger_s,
        "legato_tail": thresholds.legato_tail_s,
    }
    reference = {
        "merge_gap": normal.merge_gap_s(thresholds.bpm),
        "min_duration": normal.min_duration_s(thresholds.bpm),
        "legato_trigger": normal.legato_trigger_s(thresholds.bpm),
        "legato_tail": normal.legato_tail_s(thresholds.bpm),
    }
    return {
        "profile": thresholds.play_speed,
        "k": round(thresholds.play_speed_k, 3),
        "scaled_ms": {name: _ms(value) for name, value in scaled.items()},
        "normal_ms": {name: _ms(value) for name, value in reference.items()},
        "physical_ms": {
            "min_gap": _ms(thresholds.min_gap_s),
            "motor_floor": _ms(thresholds.motor_floor_s),
        },
    }


def stem_policy_block(
    notes: Sequence[NoteEvent],
    config: HumanizeSettings,
    policies: StemPolicySettings | None,
    *,
    bpm: float,
    quantize: str | None = None,
) -> dict[str, Any]:
    """The ``stem_policies`` block: what actually applied to every stem.

    The owner asked for the policies to be visible in the sidecar, not only heard in
    the MIDI: for each stem that reached the stage it writes the label of the policy
    (``strict``, ``soft``, ``bass``, ``none``), the four effective knobs and the
    milliseconds they resolve to at this tempo, plus ``overridden`` /
    ``overridden_fields`` when a command-line flag had already fixed a knob and the
    policy therefore did not get its way.

    ``enabled`` is ``--stem-policies on``.  With the table off every stem is listed
    with ``policy: null`` and the global settings, so the two runs can be compared row
    by row.  A direct call with a bare :class:`HumanizeSettings` has no table at all
    and gets no block: there was nothing to switch.
    """
    if policies is None:
        return {}
    block: dict[str, Any] = {
        "enabled": bool(policies.enabled),
        "overridden_fields": sorted(policies.overrides),
        "stems": {},
    }
    stems = sorted({note.stem for note in notes if note.stem})
    for stem in stems:
        resolution = policies.resolve(stem, config)
        thresholds = thresholds_for(
            bpm,
            resolution.settings,
            quantize=quantize,
            drop_short=resolution.settings.drop_short,
        )
        policy = policies.for_stem(stem) if policies.enabled else None
        register = (
            None if policy is None or policy.pitch_range is None else list(policy.pitch_range)
        )
        block["stems"][stem] = {
            "policy": resolution.policy,
            "applied": resolution.applied,
            "play_speed": resolution.settings.play_speed,
            "play_speed_k": round(resolution.settings.play_speed_k(), 3),
            "drop_short": resolution.settings.drop_short,
            "key_filter": resolution.settings.key_filter,
            "split_basis": resolution.settings.split_basis,
            # The two statements about the *material* of the stem rather than about the
            # cleanup: the register (physics of the instrument) and the vertical split
            # (two players in one source).  Both are read by the stage itself, so a row
            # with ``split_simultaneity`` is the row that produced ``.rhythm``/``.lead``.
            "split_simultaneity": bool(policy is not None and policy.split_simultaneity),
            # The register is not a knob of the stage but physics of the instrument:
            # it is written here so a row says why the guitar of this run has no note
            # above E6, ``None`` meaning "unbounded" (``other``, the kit).
            "pitch_range": register,
            "min_duration_ms": _ms(thresholds.min_duration_s),
            "merge_gap_ms": _ms(thresholds.merge_gap_s),
            "drop_short_ms": _ms(thresholds.drop_short_s),
            "overridden": resolution.overridden,
            "overridden_fields": list(resolution.overridden_fields),
        }
    return block


def _stem_snapshot(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
    unit_s: float,
    short_s: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-stem note count, close pairs, short notes and grid offset before/after.

    ``short_s`` is the duration a note must reach to stop counting as short — the
    short-note line of the run (:func:`humanize` passes the sixteenth, or the
    profile's own minimum when a ``fast`` profile allows shorter notes).  It
    defaults to the unit, which is what a stage without a profile promises.
    """
    short_ref = unit_s if short_s is None else short_s
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            grouped.setdefault(note.stem or "track", []).append(note)
    snapshot: dict[str, dict[str, Any]] = {}
    for stem, group in grouped.items():
        short, total = count_short_notes(group, short_ref)
        snapshot[stem] = {
            "notes": len(group),
            "pairs": count_close_pairs(group),
            "short": short,
            "total": total,
            "offset_s": median_offset(group, grid),
            "density": attack_density(group),
            "short_ref": short_ref,
        }
    return snapshot


def _stem_rows(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    *,
    merge: MergeCounts,
    min_gap: MergeCounts,
    legato: dict[str, int],
    closed: dict[str, int],
    extended: dict[str, int],
    deleted: dict[str, int],
    dropped: dict[str, int],
    quantized: dict[str, int],
    align: AlignReport,
) -> dict[str, dict[str, Any]]:
    """Join the snapshots and the per-stem counters into one block per stem."""
    empty = {
        "notes": 0,
        "pairs": 0,
        "short": 0,
        "total": 0,
        "offset_s": None,
        "density": 0.0,
        "short_ref": 0.0,
    }
    rows: dict[str, dict[str, Any]] = {}
    for stem in sorted(set(before) | set(after)):
        old = before.get(stem, empty)
        new = after.get(stem, empty)
        rows[stem] = {
            "role": (
                "reference" if stem == align.reference
                else "percussion" if stem in PERCUSSION_STEMS
                else "melodic"
            ),
            "notes_before": int(old["notes"]),
            "notes_after": int(new["notes"]),
            "merged_velocity": merge.merged_velocity.get(stem, 0),
            "merged_gap": merge.merged_gap.get(stem, 0),
            "merged_min_gap": min_gap.merged_gap.get(stem, 0),
            "merged_motor": min_gap.merged_motor.get(stem, 0),
            "kept_repeat": merge.kept_repeat.get(stem, 0),
            "kept_gap": merge.kept_gap.get(stem, 0) + min_gap.kept_gap.get(stem, 0),
            "kept_tremolo": min_gap.kept_tremolo.get(stem, 0),
            "gap_normalized": merge.gap_normalized.get(stem, 0),
            "legato": int(legato.get(stem, 0)),
            "gaps_closed": int(closed.get(stem, 0)),
            "extended": int(extended.get(stem, 0)),
            "deleted": int(deleted.get(stem, 0)),
            "dropped_short": int(dropped.get(stem, 0)),
            "quantized": int(quantized.get(stem, 0)),
            "pairs_before": int(old["pairs"]),
            "pairs_after": int(new["pairs"]),
            "short_before": int(old["short"]),
            "short_after": int(new["short"]),
            "attack_rate_before": round(float(old["density"]), 2),
            "attack_rate_after": round(float(new["density"]), 2),
            #: what "short" meant for this row: the effective min_duration of the run.
            "short_ref_ms": _ms(new["short_ref"]),
            "torn_share_before": _share(int(old["pairs"]), int(old["total"])),
            "torn_share_after": _share(int(new["pairs"]), int(new["total"])),
            "short_share_before": _share(int(old["short"]), int(old["total"])),
            "short_share_after": _share(int(new["short"]), int(new["total"])),
            "offset_before_ms": _ms(old["offset_s"]),
            "offset_after_ms": _ms(new["offset_s"]),
            "shift_ms": _ms(align.shift.get(stem, 0.0)),
            "residual_ms": _ms(align.residual.get(stem)),
        }
    return rows


def _totals(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sum the per-stem rows into the ``totals`` block of ``humanize.json``.

    The two acceptance shares are aggregated over the **melodic** rows only: the
    owner's criterion is about notes that are held and repeated, and a drum hit is
    neither.  Percussion keeps its own numbers in ``stems``.  ``short_share_*`` is
    measured against the short-note line of the run (the sixteenth, or the profile's
    minimum when it is shorter); the sixteenth share of the song is added by
    :func:`humanize` as ``short_share_of_sixteenth``.
    """

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in rows.values())

    melodic = [row for row in rows.values() if row["role"] != "percussion"]

    def share(key: str, count: str) -> float:
        notes = sum(int(row.get(count) or 0) for row in melodic)
        hits = sum(int(row.get(key) or 0) for row in melodic)
        return _share(hits, notes)

    return {
        "notes_before": total("notes_before"),
        "notes_after": total("notes_after"),
        "merged_velocity": total("merged_velocity"),
        "merged_gap": total("merged_gap"),
        "merged_min_gap": total("merged_min_gap"),
        "merged_motor": total("merged_motor"),
        "merged": total("merged_velocity") + total("merged_gap") + total("merged_min_gap")
        + total("merged_motor"),
        "kept_repeat": total("kept_repeat"),
        "kept_gap": total("kept_gap"),
        "kept_tremolo": total("kept_tremolo"),
        "gap_normalized": total("gap_normalized"),
        "legato": total("legato"),
        "gaps_closed": total("gaps_closed"),
        "extended": total("extended"),
        "deleted": total("deleted"),
        "dropped_short": total("dropped_short"),
        "quantized": total("quantized"),
        "pairs_before": total("pairs_before"),
        "pairs_after": total("pairs_after"),
        "torn_share_before": share("pairs_before", "notes_before"),
        "torn_share_after": share("pairs_after", "notes_after"),
        "short_share_before": share("short_before", "notes_before"),
        "short_share_after": share("short_after", "notes_after"),
    }


def _share(count: int, total: int) -> float:
    """``count / total`` as a float, ``0.0`` when there is nothing to divide by."""
    return float(count) / float(total) if total else 0.0


def _add_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    """Per-stem sums of two counter dictionaries."""
    summed = dict(left)
    for stem, count in right.items():
        summed[stem] = summed.get(stem, 0) + count
    return summed


def _ms(seconds: float | None) -> float | None:
    """Seconds to milliseconds, rounded, ``None`` preserved."""
    return None if seconds is None else round(float(seconds) * 1000.0, 2)


def _drop(note: NoteEvent, reason: str) -> None:
    """Mark a note as absorbed by the stage, keeping the first reason."""
    note.rejected = True
    note.reject_reason = note.reject_reason or reason
    note.confidence = 0.0


def _flag(note: NoteEvent, label: str) -> None:
    """Пометить ноту, не выбрасывая её: владелец видит спорное, а не теряет молча."""
    if label not in note.flags:
        note.flags = (*note.flags, label)


def _humanize_settings(settings: Settings | HumanizeSettings | None) -> HumanizeSettings:
    """Accept either the whole :class:`Settings` or the stage's own block."""
    if isinstance(settings, Settings):
        return settings.humanize
    if isinstance(settings, HumanizeSettings):
        return settings
    return HumanizeSettings()


def _emit(progress: Any, message: str) -> None:
    """Call ``progress`` if any; keeps the call sites one-liners."""
    if progress is not None:
        progress(message)
