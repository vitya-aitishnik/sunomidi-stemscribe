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
   :class:`~stemscribe.config.HumanizeSettings`.

Whether two same-pitch notes a few tens of milliseconds apart are one torn press
or a real repetition is decided by **velocity first, gap second** (the owner's
rule, and the reason the numbers below are not BPM-dependent):

* velocities within ``merge_velocity_soft`` (12) — the model cut one press into
  pieces, because a player striking twice would not hit twice at the same
  strength; merge, even across ``merge_hard_gap_s`` (120 ms) of silence;
* velocities at least ``merge_velocity_hard`` (28) apart — two real attacks; keep
  both, but push them apart to at least MIN_GAP so the pair does not read as a
  double trigger;
* anything in between — the gap decides, at half a sixteenth.

A chord (notes starting within ``chord_window_s`` of each other) is decided as a
body: the median velocity difference over the matching pitches picks the rule for
the whole chord, and a note that disagrees with the majority stays on its own.

Order is fixed and matters:

    1. MERGE       (melodic) — velocity/gap, chords decided as a body
    2. MIN_GAP     (every stem) — hard merge of anything still closer than 1/32
    3. MIN_DUR     (melodic) — lengthen or drop what is short *after* the merges
    4. ALIGN       (every stem) — bring the stems to one offset
    5. QUANTIZE    (opt-in, every stem)

MIN_DUR comes last on purpose: a 40 ms fragment that merges with its neighbour
becomes a 240 ms note and must not be deleted before it gets the chance.  Deletion
is the final clean-up, not the first filter.  ALIGN comes after the clean-up so the
median it measures is the median of the attacks that are actually exported, and
QUANTIZE comes last because it is the only step allowed to move an attack off the
position the alignment just established.

Nothing is deleted silently: a note that loses its identity to a merge becomes
``rejected`` with reason ``merged:<pitch>``, a blip below the song's 20th velocity
percentile becomes ``rejected`` with ``short_quiet``.  Both stay in the list, so the
sidecar keeps the evidence and the A/B can be replayed.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Final

from .config import DEFAULT_BPM, HumanizeSettings, Settings
from .rhythm import AnalysisResult
from .transcription import NoteEvent
from .velocity import PERCUSSION_STEMS

#: Reject reason of a fragment that was folded into the note before it.
REASON_MERGED: Final[str] = "merged"

#: Reject reason of a note too short to be playing and too quiet to matter.
REASON_SHORT_QUIET: Final[str] = "short_quiet"

#: Window of the "one press, not three" metric written into the sidecar.
PAIR_WINDOW_S: Final[float] = 0.080

#: Beats of extra grid generated before and after the tracked ones, so that a
#: pickup before the first beat and a note after the last one still snap.
GRID_EXTENSION_BEATS: Final[int] = 4

#: A stem whose median stays this far from the reference after the shift has no
#: single latency to compensate (its onsets are spread over the whole subdivision):
#: the sidecar says so instead of pretending the alignment worked.
ALIGN_WARN_RESIDUAL_S: Final[float] = 0.005


# --- thresholds -----------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Thresholds:
    """The tempo-derived numbers of one run; written into ``humanize.json``."""

    bpm: float
    beat_s: float
    merge_gap_s: float
    min_duration_s: float
    min_gap_s: float
    merge_hard_gap_s: float
    merge_velocity_soft: int
    merge_velocity_hard: int
    chord_window_s: float
    quantize_step_s: float | None
    quantize_shift_s: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary in milliseconds, for the sidecar."""
        return {
            "bpm": round(self.bpm, 3),
            "beat_ms": round(self.beat_s * 1000.0, 1),
            "merge_gap_ms": round(self.merge_gap_s * 1000.0, 1),
            "merge_hard_gap_ms": round(self.merge_hard_gap_s * 1000.0, 1),
            "merge_velocity_soft": self.merge_velocity_soft,
            "merge_velocity_hard": self.merge_velocity_hard,
            "chord_window_ms": round(self.chord_window_s * 1000.0, 1),
            "min_gap_ms": round(self.min_gap_s * 1000.0, 1),
            "min_duration_ms": round(self.min_duration_s * 1000.0, 1),
            "quantize_step_ms": (
                None if self.quantize_step_s is None else round(self.quantize_step_s * 1000.0, 1)
            ),
            "quantize_max_shift_ms": round(self.quantize_shift_s * 1000.0, 1),
        }


def thresholds_for(
    bpm: float,
    settings: Settings | HumanizeSettings | None = None,
    *,
    quantize: str | None = None,
) -> Thresholds:
    """Resolve the milliseconds every rule of this stage uses at ``bpm``.

    Nothing downstream hard-codes a duration: at 88 BPM a sixteenth is 170 ms and
    the merge window saturates at its 80 ms cap, while at 55 BPM the same
    sixteenth is 273 ms and the cap is what keeps the rule from swallowing real
    repeated notes.  The velocity thresholds, by contrast, are *not* tempo-scaled
    — a strike is a strike at any tempo.

    A missing tempo falls back to :data:`stemscribe.config.DEFAULT_BPM` instead of
    failing: a run without analysis still gets a usable note text.
    """
    config = _humanize_settings(settings)
    tempo = float(bpm) if bpm and bpm > 0 else DEFAULT_BPM
    step = config.quantize_step_s(tempo, quantize)
    return Thresholds(
        bpm=tempo,
        beat_s=config.beat_s(tempo),
        merge_gap_s=config.merge_gap_s(tempo),
        min_duration_s=config.min_duration_s(tempo),
        min_gap_s=config.min_gap_s(tempo),
        merge_hard_gap_s=config.merge_hard_gap_s,
        merge_velocity_soft=config.merge_velocity_soft,
        merge_velocity_hard=config.merge_velocity_hard,
        chord_window_s=config.chord_window_s,
        quantize_step_s=step,
        quantize_shift_s=config.quantize_max_share * step if step is not None else 0.0,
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
    """Same-pitch pairs whose silence is shorter than ``window_s``.

    This is the metric behind "three presses instead of one": two notes of one
    pitch separated by 0–80 ms of silence are heard as one ragged attack.  The
    count is taken over accepted notes, so it can be compared before and after the
    stage (fragments folded away stay in the list as ``rejected`` on purpose).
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
            if 0.0 <= gap < window_s:
                pairs += 1
    return pairs


# --- merge ----------------------------------------------------------------------


@dataclass(slots=True)
class MergeCounts:
    """How the merge pass decided, per stem — the owner's three numbers."""

    #: notes folded away because their velocities said "same press".
    merged_velocity: dict[str, int] = field(default_factory=dict)
    #: notes folded away because the gap said so (velocities inconclusive).
    merged_gap: dict[str, int] = field(default_factory=dict)
    #: pairs kept as two attacks because their velocities said "played twice".
    kept_repeat: dict[str, int] = field(default_factory=dict)
    #: pairs kept because the gap was already wider than the merge window.
    kept_gap: dict[str, int] = field(default_factory=dict)
    #: repetitions pushed apart so that they no longer read as a double trigger.
    gap_normalized: dict[str, int] = field(default_factory=dict)

    def merged(self) -> dict[str, int]:
        """Notes absorbed per stem, whatever the reason."""
        return _add_counts(self.merged_velocity, self.merged_gap)

    def totals(self) -> dict[str, int]:
        """Song-wide counters, for ``humanize.json`` and the CLI."""
        return {
            "merged_velocity": sum(self.merged_velocity.values()),
            "merged_gap": sum(self.merged_gap.values()),
            "kept_repeat": sum(self.kept_repeat.values()),
            "kept_gap": sum(self.kept_gap.values()),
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


def merge_fragments(
    notes: Sequence[NoteEvent],
    *,
    gap_s: float,
    min_gap_s: float = 0.0,
    max_gap_s: float | None = None,
    velocity_soft: int | None = None,
    velocity_hard: int | None = None,
    chord_window_s: float = 0.015,
    stems: Sequence[str] | None = None,
    reason: str = REASON_MERGED,
) -> MergeCounts:
    """Fold torn fragments of one press into one note, decision by decision.

    Two neighbouring notes of the same pitch are one press when their velocities
    are within ``velocity_soft`` (the model cut one attack in pieces; a player does
    not hit twice at the same strength), two attacks when their velocities are at
    least ``velocity_hard`` apart, and in between the gap decides: below ``gap_s``
    it is one press, above it two.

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
            kept: NoteEvent | None = None
            for note in sequence:
                if kept is None:
                    kept = note
                    continue
                gap = note.start - kept.end
                if gap >= window:
                    kept = note
                    continue
                if pure_gap:
                    if gap < gap_s:
                        _fold(kept, note, reason, counts.merged_gap, stem)
                    else:
                        counts.kept_gap[stem] = counts.kept_gap.get(stem, 0) + 1
                        kept = note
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
                    _fold(kept, note, reason, bucket, stem)
                    continue

                if by_velocity:
                    counts.kept_repeat[stem] = counts.kept_repeat.get(stem, 0) + 1
                    _ensure_gap(kept, note, min_gap_s, counts.gap_normalized, stem)
                else:
                    counts.kept_gap[stem] = counts.kept_gap.get(stem, 0) + 1
                kept = note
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
) -> None:
    """Fold ``right`` into ``left``: one press, held, with the louder attack."""
    left.end = max(left.end, right.end)
    if right.velocity > left.velocity:
        left.velocity = right.velocity
    left.confidence = max(left.confidence, right.confidence)
    left.flags = tuple(dict.fromkeys((*left.flags, *right.flags)))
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


# --- min duration ---------------------------------------------------------------


def enforce_min_duration(
    notes: Sequence[NoteEvent],
    *,
    min_duration_s: float,
    quiet_velocity: float | None = None,
    stems: Sequence[str] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Lengthen notes shorter than ``min_duration_s``; drop the inaudible ones.

    Runs *last* of the three note-text rules, on the text the merges left behind:
    a 40 ms fragment that joined its neighbour is 240 ms long by now and must not be
    deleted before it gets the chance to exist.

    After that, a short note is two different things.  A loud one near the top of
    the stem is a grace note or a pick attack whose tail the model clipped: it gets
    stretched.  A quiet one is debris in a gap of the arrangement, and stretching it
    would invent a note the owner then deletes by hand — it is rejected when its
    velocity is below ``quiet_velocity`` (the song's 20th percentile).  Percussion is
    never touched: a hi-hat *is* 40 ms long.

    The stretched tail never runs into the next attack of the same pitch, so the
    rule cannot create an overlap the next stage would have to undo.

    Returns ``({stem: extended}, {stem: deleted})``.
    """
    grouped: dict[tuple[str, int], list[NoteEvent]] = {}
    for note in notes:
        if note.rejected:
            continue
        if stems is not None and note.stem not in stems:
            continue
        grouped.setdefault((note.stem, note.pitch), []).append(note)

    extended: dict[str, int] = {}
    deleted: dict[str, int] = {}
    for (stem, _pitch), group in grouped.items():
        group.sort(key=lambda item: item.start)
        for index, note in enumerate(group):
            if note.duration >= min_duration_s:
                continue
            if quiet_velocity is not None and note.velocity < quiet_velocity:
                _drop(note, REASON_SHORT_QUIET)
                deleted[stem] = deleted.get(stem, 0) + 1
                continue
            target = note.start + min_duration_s
            if index + 1 < len(group):
                target = min(target, group[index + 1].start)
            note.end = max(target, note.start + 0.001)
            extended[stem] = extended.get(stem, 0) + 1
    return extended, deleted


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


def quantize_notes(
    notes: Sequence[NoteEvent],
    grid: Sequence[float],
    *,
    step_s: float,
    max_share: float = 0.30,
) -> dict[str, int]:
    """Snap attacks to the grid when the move stays inside ``max_share`` of a step.

    A note further than that from the grid was not played on it (or the grid is
    wrong there); pulling it in would turn a deliberate placement into a mistake.
    The note keeps its length, so only its position moves.

    Returns ``{stem: notes moved}``.
    """
    moved: dict[str, int] = {}
    if not grid or step_s <= 0.0:
        return moved
    limit = max_share * step_s
    for note in notes:
        if note.rejected:
            continue
        target = nearest_grid(note.start, grid)
        if target is None:  # pragma: no cover - guarded by the grid check above
            continue
        delta = target - note.start
        if abs(delta) > limit or abs(delta) < 1e-9:
            continue
        duration = max(note.end - note.start, 0.001)
        note.start = max(0.0, target)
        note.end = note.start + duration
        moved[note.stem] = moved.get(note.stem, 0) + 1
    return moved


# --- orchestration --------------------------------------------------------------


@dataclass(slots=True)
class HumanizeStats:
    """Everything the stage did, per stem and in total (``humanize.json``)."""

    bpm: float
    thresholds: dict[str, Any] = field(default_factory=dict)
    reference_stem: str | None = None
    #: stem -> counters, offsets and role; see :meth:`as_dict`.
    stems: dict[str, dict[str, Any]] = field(default_factory=dict)
    totals: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Payload of ``humanize.json``: thresholds, per-stem work, totals."""
        return {
            "milestone": "M5.5",
            "bpm": round(self.bpm, 3),
            "thresholds": self.thresholds,
            "reference_stem": self.reference_stem,
            "stems": self.stems,
            "totals": self.totals,
            "warnings": self.warnings,
        }

    def summary_line(self) -> str:
        """One Russian line for the CLI."""
        totals = self.totals
        return (
            f"нормализация нотного текста: склеено по velocity {totals.get('merged_velocity', 0)}, "
            f"по зазору {totals.get('merged_gap', 0)}, "
            f"MIN_GAP {totals.get('merged_min_gap', 0)}, "
            f"оставлено повтором {totals.get('kept_repeat', 0)}, "
            f"удлинено {totals.get('extended', 0)}, удалено {totals.get('deleted', 0)}; "
            f"нот {totals.get('notes_before', 0)} → {totals.get('notes_after', 0)}"
        )


def humanize(
    notes: Sequence[NoteEvent],
    *,
    bpm: float = 0.0,
    analysis: AnalysisResult | None = None,
    settings: Settings | HumanizeSettings | None = None,
    quantize: str | None = None,
    progress: Any = None,
) -> HumanizeStats:
    """Clean the note text up so the MIDI sounds played instead of transcribed.

    Runs MERGE → MIN_GAP → MIN_DUR → ALIGN → (opt-in) QUANTIZE over ``notes`` in
    place — in that order, for the reason the module docstring gives: a fragment is
    merged before it can be judged too short, so the duration rule never deletes a
    note that was about to become a normal one.

    ``analysis`` supplies the beat grid; without it the two grid-dependent steps are
    skipped with a warning (a run without analysis still gets the note text
    repaired).  ``quantize`` overrides :attr:`HumanizeSettings.quantize` for one
    call — that is what the ``--quantize`` flag does.
    """
    config = _humanize_settings(settings)
    thresholds = thresholds_for(bpm, config, quantize=quantize)
    mode = config.quantize if quantize is None else quantize
    grid = grid_times(
        analysis.beats if analysis is not None else (),
        config.align_grid,
        beat_period=thresholds.beat_s,
    )
    stats = HumanizeStats(bpm=thresholds.bpm, thresholds=thresholds.as_dict())

    melodic = sorted({note.stem for note in notes if note.stem not in PERCUSSION_STEMS})
    floor = velocity_floor(notes, config.quiet_percentile, config)
    before = _stem_snapshot(notes, grid)

    # 1. MERGE — velocity first, gap second, a chord decided as a body.
    _emit(
        progress,
        f"нормализация: MERGE до {thresholds.merge_gap_s * 1000.0:.0f} мс "
        f"(по velocity до {thresholds.merge_hard_gap_s * 1000.0:.0f} мс; "
        f"стемы: {', '.join(melodic) or '—'})",
    )
    merged = merge_fragments(
        notes,
        gap_s=thresholds.merge_gap_s,
        min_gap_s=thresholds.min_gap_s,
        max_gap_s=thresholds.merge_hard_gap_s,
        velocity_soft=thresholds.merge_velocity_soft,
        velocity_hard=thresholds.merge_velocity_hard,
        chord_window_s=thresholds.chord_window_s,
        stems=melodic,
    )

    # 2. MIN_GAP — the safety net: a hard gap merge with the small window, no
    #    velocity evidence, every stem (a doubled trigger on the kit is debris).
    _emit(progress, f"нормализация: MIN_GAP {thresholds.min_gap_s * 1000.0:.0f} мс")
    gap_pass = merge_fragments(notes, gap_s=thresholds.min_gap_s)

    # 3. MIN_DUR — last of the three: what is still short after the merges is short.
    _emit(
        progress,
        f"нормализация: MIN_DUR {thresholds.min_duration_s * 1000.0:.0f} мс, "
        f"тише velocity {floor:.0f} — удаление",
    )
    extended, deleted = enforce_min_duration(
        notes,
        min_duration_s=thresholds.min_duration_s,
        quiet_velocity=floor,
        stems=melodic,
    )

    # 4. ALIGN — the stems to one offset, measured on the exported attacks.
    align = AlignReport()
    if config.align and grid:
        _emit(progress, "нормализация: ALIGN по сетке 1/16")
        align = align_stems(notes, grid, max_shift_s=config.align_max_shift_s)
        for warning in align.warnings:
            _emit(progress, f"нормализация: {warning}")
    elif config.align:
        align.warnings.append("сетка неизвестна (анализ не запускался) — ALIGN пропущен")

    # 5. QUANTIZE — opt-in, and the only step that may move an aligned attack.
    quantized: dict[str, int] = {}
    if thresholds.quantize_step_s is not None:
        if not grid:
            align.warnings.append(
                "сетка неизвестна (анализ не запускался) — квантование пропущено"
            )
        else:
            _emit(progress, f"нормализация: квантование к сетке {mode}")
            quantized = quantize_notes(
                notes,
                grid,
                step_s=thresholds.quantize_step_s,
                max_share=config.quantize_max_share,
            )

    after = _stem_snapshot(notes, grid)
    stats.reference_stem = align.reference
    stats.warnings = list(align.warnings)
    stats.stems = _stem_rows(
        before,
        after,
        merge=merged,
        min_gap=gap_pass,
        extended=extended,
        deleted=deleted,
        quantized=quantized,
        align=align,
    )
    stats.totals = _totals(stats.stems)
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


def _stem_snapshot(
    notes: Sequence[NoteEvent], grid: Sequence[float]
) -> dict[str, dict[str, Any]]:
    """Per-stem note count, close-pair count and grid offset before/after a step."""
    grouped: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            grouped.setdefault(note.stem or "track", []).append(note)
    snapshot: dict[str, dict[str, Any]] = {}
    for stem, group in grouped.items():
        snapshot[stem] = {
            "notes": len(group),
            "pairs": count_close_pairs(group),
            "offset_s": median_offset(group, grid),
        }
    return snapshot


def _stem_rows(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    *,
    merge: MergeCounts,
    min_gap: MergeCounts,
    extended: dict[str, int],
    deleted: dict[str, int],
    quantized: dict[str, int],
    align: AlignReport,
) -> dict[str, dict[str, Any]]:
    """Join the snapshots and the per-stem counters into one block per stem."""
    rows: dict[str, dict[str, Any]] = {}
    for stem in sorted(set(before) | set(after)):
        old = before.get(stem, {"notes": 0, "pairs": 0, "offset_s": None})
        new = after.get(stem, {"notes": 0, "pairs": 0, "offset_s": None})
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
            "kept_repeat": merge.kept_repeat.get(stem, 0),
            "kept_gap": merge.kept_gap.get(stem, 0) + min_gap.kept_gap.get(stem, 0),
            "gap_normalized": merge.gap_normalized.get(stem, 0),
            "extended": int(extended.get(stem, 0)),
            "deleted": int(deleted.get(stem, 0)),
            "quantized": int(quantized.get(stem, 0)),
            "pairs_before": int(old["pairs"]),
            "pairs_after": int(new["pairs"]),
            "offset_before_ms": _ms(old["offset_s"]),
            "offset_after_ms": _ms(new["offset_s"]),
            "shift_ms": _ms(align.shift.get(stem, 0.0)),
            "residual_ms": _ms(align.residual.get(stem)),
        }
    return rows


def _totals(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sum the per-stem rows into the ``totals`` block of ``humanize.json``."""

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in rows.values())

    return {
        "notes_before": total("notes_before"),
        "notes_after": total("notes_after"),
        "merged_velocity": total("merged_velocity"),
        "merged_gap": total("merged_gap"),
        "merged_min_gap": total("merged_min_gap"),
        "merged": total("merged_velocity") + total("merged_gap") + total("merged_min_gap"),
        "kept_repeat": total("kept_repeat"),
        "kept_gap": total("kept_gap"),
        "gap_normalized": total("gap_normalized"),
        "extended": total("extended"),
        "deleted": total("deleted"),
        "quantized": total("quantized"),
        "pairs_before": total("pairs_before"),
        "pairs_after": total("pairs_after"),
    }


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
