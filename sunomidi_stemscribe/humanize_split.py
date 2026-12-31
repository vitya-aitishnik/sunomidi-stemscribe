"""Взвешенное деление стема по весам — вынесено из :mod:`sunomidi_stemscribe.humanize`.

Модуль держит весь блок ``--split-basis weights``: семь признаков (:data:`SPLIT_FEATURES`)
и их фиксированные преобразования, индекс сырых признаков (:class:`RawFeatureIndex`),
детерминированный k-means, выбор k, имена кластеров по центроидам, оценку устойчивости
и :func:`split_by_weights`, который всё это применяет к нотам, и :class:`SplitReport` —
``split`` блок ``humanize.json``, общий для всех баз деления.

Поведение и публичный API не менялись: ``humanize.py`` реэкспортирует имена отсюда, так
что ``from sunomidi_stemscribe.humanize import split_by_weights`` работает как раньше.
Зависимость односторонняя — этот модуль импортирует только ``config`` и
``transcription``; два мелких помощника монолита (``_ms``, ``attack_density``) берутся
поздним импортом внутри :func:`split_by_weights`, чтобы на уровне импорта цикла не было.
"""

from __future__ import annotations

import hashlib
import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Final

from .config import HumanizeSettings
from .transcription import NoteEvent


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
    # ``_ms`` and ``attack_density`` stayed in the monolith — other stages read them too.
    # The import is deferred so this module does not need ``humanize.py`` at import time
    # (``humanize.py`` imports this module for the re-exports; a top-level import would
    # close the cycle).
    from .humanize import _ms, attack_density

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
        # The per-note feature matrix is diagnostics only and costs hundreds of KB on a
        # long dense stem, so the setting decides whether it is written at all.  The key
        # stays in the sidecar as an empty list: one shape for every run.
        report.features[stem] = (
            [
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
            if settings.split_write_features
            else []
        )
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
