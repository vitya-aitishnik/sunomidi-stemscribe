"""Stage 4 — velocity calibration and cross-stem conflict resolution (M5).

The point of the whole project: velocity must reflect the *attack* of the
instrument in its own frequency band, not the loudness of the mix, and a note
must not appear in two stems at once.  Thresholds come from
:class:`~sunomidi_stemscribe.config.VelocitySettings` and
:class:`~sunomidi_stemscribe.config.ConflictSettings`; nothing here hard-codes a number.

The stage runs in five steps, in this order (:func:`refine_notes`):

1. **measure** — the power of the stem audio in a narrow band around each
   note's fundamental, in the first 50 ms after its attack
   (:func:`measure_attack_energy`).  The value is stored on the note as
   ``energy_db`` and is the only dynamic evidence M5 trusts: the model's
   ``127 * amplitude`` is a loudness guess, and demucs stems have wildly
   different levels, so both bass and guitars would otherwise collapse onto
   "all notes at 90".
2. **drop notes the stem does not contain** (:func:`reject_weak_stem_notes`) — a
   note 40 dB below its own stem's p95 has no energy in the band it claims, so it
   is not something this instrument plays: basic-pitch keeps emitting notes
   through the gaps of a stem (measured: 40 % of the test bass stem is below
   -70 dB RMS and a quarter of its bass notes come from there, all at -90 dB).
   The mix is loud at those moments, so the note is either invented or belongs to
   another instrument — either way it does not belong in this track.
3. **resolve duplicates** (:func:`resolve_conflicts`) — the same pitch
   overlapping by more than 70 % in two stems is one note heard twice: the stem
   whose band energy leads by 3 dB keeps it, the loser is marked
   ``rejected`` with ``duplicate:<winner stem>``.  Percussion is never compared
   with melodic stems: GM kick 36 and a bass C1 are the same MIDI number but not
   the same note.
4. **filter harmonic ghosts** (:func:`filter_harmonics`) — inside one stem, a
   note whose sub-harmonic (12, 19 or 24 semitones down) starts at the same
   moment, carries at least 60 % of its energy and leads by 6 dB is the
   harmonic of that lower note, not a played note.
5. **calibrate and score** (:func:`apply_velocity_calibration`,
   :func:`assign_confidence`) — the song's own energy percentiles map onto
   ``min_velocity..max_velocity`` through the gamma curve, and every note gets a
   confidence that combines the model's own certainty with the evidence M5
   measured.  Both land in the sidecar JSON written by
   :mod:`sunomidi_stemscribe.melodic`, so the DAW can filter "sure" from "doubtful".

Rejected notes are never deleted: they stay in the list with a reason and a
zero confidence, which is what makes the A/B "before/after" comparison of
PLAN.md M5 possible from the files alone.

Heavy imports (numpy, librosa) happen inside the functions, so ``sunomidi_stemscribe
--help`` still starts on a bare interpreter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .config import ConflictSettings, Settings, VelocitySettings
from .transcription import NoteEvent

# --- constants ------------------------------------------------------------------

#: Stems whose notes are percussion hits, not pitched notes.  They are excluded
#: from band-energy measurement (a GM hat's note number says nothing about its
#: pitch) and from cross-stem duplicate resolution.
PERCUSSION_STEMS: Final[frozenset[str]] = frozenset(
    {"drums", "kick", "snare", "toms", "hihat", "open_hihat", "cymbals", "percussion"}
)

#: Intervals, in semitones below a note, at which its harmonics can appear:
#: 2nd harmonic (octave), 3rd (octave + fifth) and 4th (two octaves).
SUBHARMONIC_INTERVALS: Final[tuple[int, ...]] = (12, 19, 24)

#: Reject-reason prefixes; the sidecar keeps the full string.
REASON_DUPLICATE: Final[str] = "duplicate:"
REASON_HARMONIC: Final[str] = "harmonic:"
REASON_WEAK_IN_STEM: Final[str] = "weak_in_stem"

#: Flag for a duplicate that could not be decided by measured energy.
FLAG_AMBIGUOUS_DUPLICATE: Final[str] = "ambiguous_duplicate"
#: Flag for a note whose confidence fell below ``ConflictSettings.min_confidence``.
FLAG_LOW_CONFIDENCE: Final[str] = "low_confidence"

#: Audio a caller can hand in instead of file paths: stem name -> (samples, sr).
AudioMap = Mapping[str, tuple[Any, int]]


# --- velocity -------------------------------------------------------------------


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
    if not energies:
        return []
    values = [_energy_or_zero(energy) for energy in energies]
    curve = build_curve(values, config)
    return [curve.velocity_for(value) for value in values]


def build_curve(energies: Sequence[float], settings: VelocitySettings) -> VelocityCurve:
    """Build the p5..p95 velocity curve for one song (or one stem).

    Percentiles over the song, not over absolute amplitude, so a
    compressor-heavy mix still yields a lively velocity spread.  ``None``
    entries (unmeasured notes) are ignored; a list without a single usable value
    gives a degenerate curve, and
    :meth:`VelocityCurve.velocity_for` then answers
    :attr:`VelocitySettings.fallback_velocity`.
    """
    values = [float(energy) for energy in energies if energy is not None]
    if not values:
        # Degenerate curve: zero span makes velocity_for() answer the fallback.
        return VelocityCurve(low_energy=0.0, high_energy=0.0, settings=settings)
    return VelocityCurve(
        low_energy=_percentile(values, settings.low_percentile),
        high_energy=_percentile(values, settings.high_percentile),
        settings=settings,
    )


def build_stem_curves(
    notes: Sequence[NoteEvent],
    settings: Settings | VelocitySettings,
) -> dict[str, VelocityCurve]:
    """One velocity curve per melodic stem, built from that stem's own notes.

    PLAN.md asks for a per-song calibration; doing it per stem is the honest
    reading of it, because demucs leaves the stems at very different levels (the
    bass stem is typically 10 dB hotter than ``other``).  A single song-wide
    curve would push the whole bass track to 127 and the whole guitar track to
    30 — the "all notes sound the same" failure this stage exists to fix.  Within
    a stem the curve is still the song's own p5..p95 of that instrument's notes.
    """
    config = settings.velocity if isinstance(settings, Settings) else settings
    grouped: dict[str, list[float]] = {}
    for note in notes:
        if note.rejected or note.energy_db is None or _is_percussion(note):
            continue
        grouped.setdefault(note.stem, []).append(note.energy_db)
    return {stem: build_curve(values, config) for stem, values in sorted(grouped.items())}


@dataclass(slots=True, frozen=True)
class VelocityCurve:
    """Per-song linear map from measured energy to MIDI velocity."""

    #: energy value that maps to ``min_velocity`` (song p5 by default).
    low_energy: float = 0.0
    #: energy value that maps to ``max_velocity`` (song p95 by default).
    high_energy: float = 1.0
    settings: VelocitySettings = VelocitySettings()

    def velocity_for(self, energy: float) -> int:
        """Map one energy measurement onto the configured MIDI range.

        The clamped position between p5 and p95 is raised to
        :attr:`VelocitySettings.gamma` before it is scaled, which is the
        "gamma mapping" of the plan: ``gamma < 1`` lifts quiet notes towards the
        middle of the range (MIDI velocity follows perceived loudness, not
        amplitude), ``gamma > 1`` pushes them down.
        """
        span = self.high_energy - self.low_energy
        if span <= 0.0:
            return self.settings.fallback_velocity
        position = (float(energy) - self.low_energy) / span
        position = min(1.0, max(0.0, position))
        gamma = self.settings.gamma
        if gamma != 1.0:
            position = position**gamma
        low, high = self.settings.min_velocity, self.settings.max_velocity
        return int(round(low + position * (high - low)))


def apply_velocity_calibration(
    notes: Sequence[NoteEvent],
    settings: Settings | VelocitySettings | None = None,
    *,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    curves: Mapping[str, VelocityCurve] | None = None,
    progress: Any = None,
) -> list[NoteEvent]:
    """Return ``notes`` with velocities calibrated from the measured attack.

    Notes with a measured band energy get ``curve.velocity_for(energy_db)`` with
    that stem's curve; percussion keeps the M3 velocity (it comes from the attack
    peak and is already percentile-calibrated), and a melodic note whose stem
    could not be measured keeps whatever M4 derived from the model amplitude.
    Nothing is invented: a note without evidence is not silently "repaired".
    """
    config = settings.velocity if isinstance(settings, Settings) else settings or VelocitySettings()
    measure_attack_energy(
        notes, config, audio=audio, stems=stems, progress=progress
    )
    selected = dict(curves) if curves is not None else _curves_for(notes, config)
    for note in notes:
        if note.rejected or note.energy_db is None:
            continue
        curve = selected.get(note.stem)
        if curve is None:
            continue
        note.velocity = int(min(127, max(1, curve.velocity_for(note.energy_db))))
    return list(notes)


# --- measurement ----------------------------------------------------------------


def measure_attack_energy(
    notes: Sequence[NoteEvent],
    settings: Settings | VelocitySettings | None = None,
    *,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    progress: Any = None,
) -> list[float | None]:
    """Measure the band energy at every note's attack and store it on the note.

    The band is the fundamental plus/minus ``band_semitones``, averaged over the
    bins it covers (so a narrow bass band and a wide treble band are comparable),
    summed through the first ``attack_window_s`` of the note.  The stem audio is
    the same one the model heard, so the measurement is in dB relative to that
    stem's full scale — good for comparing notes of one instrument and for
    comparing stems that were separated from the same mix.

    Returns the values aligned with ``notes`` for the caller that wants them
    without touching the events; skipped notes (rejected, percussion, no audio)
    come back as ``None``.
    """
    config = settings.velocity if isinstance(settings, Settings) else settings or VelocitySettings()
    energies: list[float | None] = [None] * len(notes)
    grouped: dict[str, list[int]] = {}
    for index, note in enumerate(notes):
        if note.rejected or note.energy_db is not None or _is_percussion(note):
            continue
        grouped.setdefault(note.stem, []).append(index)
    for stem, indices in grouped.items():
        loaded = _stem_audio(stem, audio, stems)
        if loaded is None:
            _emit(progress, f"{stem}: нет аудио стема, energy не измерена")
            continue
        samples, sample_rate = loaded
        for index in indices:
            note = notes[index]
            energy = band_energy_db(samples, sample_rate, note, config)
            if energy is not None:
                note.energy_db = energy
                energies[index] = energy
        _emit(progress, f"{stem}: energy по {len(indices)} нотам измерена")
    return energies


def band_energy_db(
    samples: Any,
    sample_rate: int,
    note: NoteEvent,
    settings: VelocitySettings,
) -> float | None:
    """Mean power of ``samples`` in the band around ``note`` at its attack, in dB.

    One short FFT per note instead of a whole-song spectrogram: an 8192-point
    transform on a 50 ms window resolves the 5.4 Hz bins a low bass note needs,
    while a full song at that resolution would cost hundreds of megabytes for
    no extra precision.
    """
    np = _numpy()
    first = max(0, int(round(note.start * sample_rate)))
    length = max(1, int(round(settings.attack_window_s * sample_rate)))
    window = np.asarray(samples[first : first + length], dtype=float)
    if window.size < 16:
        return None
    taper = np.hanning(window.size)
    spectrum = np.abs(np.fft.rfft(window * taper, n=max(settings.n_fft, window.size))) ** 2
    power = spectrum / float(np.sum(taper) ** 2)
    freqs = np.fft.rfftfreq(max(settings.n_fft, window.size), 1.0 / float(sample_rate))
    centre = note_frequency(note.pitch)
    factor = 2.0 ** (settings.band_semitones / 12.0)
    mask = (freqs >= centre / factor) & (freqs <= centre * factor)
    if mask.any():
        band = float(power[mask].mean())
    else:  # pragma: no cover - only for absurd FFT sizes
        index = int(np.argmin(np.abs(freqs - centre)))
        band = float(power[max(1, index - 1) : index + 2].mean())
    if band <= 0.0:
        return float(settings.energy_floor_db)
    return max(float(settings.energy_floor_db), float(10.0 * np.log10(band)))


def note_frequency(pitch: int) -> float:
    """Hz of a MIDI note number (A4 = 440 Hz)."""
    return 440.0 * 2.0 ** ((int(pitch) - 69) / 12.0)


# --- conflicts ------------------------------------------------------------------


def reject_weak_stem_notes(
    notes: Sequence[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    progress: Any = None,
) -> list[NoteEvent]:
    """Reject notes that the stem does not actually contain.

    basic-pitch keeps emitting notes through the gaps of a stem: on the test
    recording the bass stem sits below -70 dB RMS for 40 % of its length, and 77
    of its 275 notes fall into those gaps with a band energy 40-70 dB under the
    rest (-90 dB at the floor).  The mix is loud at those moments (median band
    energy -37 dB against -26 dB for the kept notes), so such a note either does
    not exist or belongs to another instrument — either way it must not sit in
    this track, where it would sound as a wrong pitch at velocity 30.

    The floor is relative — ``conflicts.stem_floor_margin_db`` dB below the stem's
    own p95 energy — so a sparse or genuinely quiet instrument keeps its notes
    and only the notes far below everything else the instrument does are dropped.
    """
    settings = settings or Settings()
    config = conflicts or settings.conflicts
    measure_attack_energy(notes, settings, audio=audio, stems=stems, progress=progress)
    by_stem: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if note.rejected or note.energy_db is None or _is_percussion(note):
            continue
        by_stem.setdefault(note.stem, []).append(note)
    for stem, group in by_stem.items():
        loudest = _percentile([note.energy_db for note in group], 95.0)
        floor = loudest - config.stem_floor_margin_db
        weak = 0
        for note in group:
            if note.energy_db < floor:
                _reject(note, REASON_WEAK_IN_STEM)
                weak += 1
        if weak:
            _emit(
                progress,
                f"{stem}: {weak} нот без энергии в своём стеме отброшено "
                f"(порог {floor:.1f} дБ)",
            )
    return list(notes)


def overlap_ratio(left: NoteEvent, right: NoteEvent) -> float:
    """Share of the shorter note that both notes sound simultaneously."""
    overlap = min(left.end, right.end) - max(left.start, right.start)
    if overlap <= 0.0:
        return 0.0
    shorter = min(left.duration, right.duration)
    if shorter <= 0.0:
        return 0.0
    return min(1.0, overlap / shorter)


def resolve_conflicts(
    notes: Sequence[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    progress: Any = None,
) -> list[NoteEvent]:
    """Drop duplicate notes that landed in two stems.

    Two notes of the same pitch whose overlap covers more than
    ``conflicts.overlap_ratio`` of the shorter one are the same sound heard
    twice.  The stem with the higher measured band energy keeps it when it leads
    by ``conflicts.energy_margin_db``; the loser becomes ``rejected`` with
    ``duplicate:<winner stem>`` and stays in the list for the sidecar.  Equal or
    unmeasurable energies mean the evidence cannot separate them, so both notes
    stay and both are marked ``ambiguous_duplicate`` with damped confidence —
    dropping a note on a coin flip is exactly what the owner would hear as a
    missing note.

    Percussion and melodic notes are never compared: GM kick 36 and a bass C1
    share a MIDI number and nothing else.
    """
    settings = settings or Settings()
    config = conflicts or settings.conflicts
    measure_attack_energy(notes, settings, audio=audio, stems=stems, progress=progress)
    buckets: dict[int, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            buckets.setdefault(note.pitch, []).append(note)

    for pitch in sorted(buckets):
        group = buckets[pitch]
        if len(group) < 2:
            continue
        ordered = sorted(
            group,
            key=lambda item: (item.energy_db is None, -(item.energy_db or 0.0), -item.duration),
        )
        kept: list[NoteEvent] = []
        for candidate in ordered:
            beaten = False
            for winner in kept:
                if winner.stem == candidate.stem:
                    continue
                if _is_percussion(winner) != _is_percussion(candidate):
                    continue
                if overlap_ratio(winner, candidate) <= config.overlap_ratio:
                    continue
                if winner.energy_db is None or candidate.energy_db is None:
                    _mark_ambiguous(winner, config)
                    _mark_ambiguous(candidate, config)
                    continue
                margin = winner.energy_db - candidate.energy_db
                if margin >= config.energy_margin_db:
                    _reject(candidate, f"{REASON_DUPLICATE}{winner.stem}")
                    previous = winner.duplicate_margin_db or 0.0
                    winner.duplicate_margin_db = round(max(previous, margin), 3)
                    beaten = True
                    break
                _mark_ambiguous(winner, config)
                _mark_ambiguous(candidate, config)
            if not beaten:
                kept.append(candidate)
    return list(notes)


def filter_harmonics(
    notes: Sequence[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    progress: Any = None,
) -> list[NoteEvent]:
    """Drop octave ghosts produced by harmonics of a lower note in the same stem.

    A note is a ghost when, inside its own stem, a note 12, 19 or 24 semitones
    below it starts at the same moment (within ``conflicts.same_onset_s``) and
    either covers its attack, its sub-harmonic carries at least
    ``conflicts.harmonic_ratio`` of its energy *and* leads it by
    ``conflicts.harmonic_db_margin`` dB.  The second condition is what keeps a
    genuinely played octave — where both notes are within a few dB — in the
    track: a harmonic is always far below its fundamental.

    The ghost is marked ``rejected`` with ``harmonic:<sub pitch>``, not deleted,
    so M5's A/B comparison can be replayed from the sidecar.
    """
    settings = settings or Settings()
    config = conflicts or settings.conflicts
    measure_attack_energy(notes, settings, audio=audio, stems=stems, progress=progress)
    by_stem: dict[str, list[NoteEvent]] = {}
    for note in notes:
        if not note.rejected:
            by_stem.setdefault(note.stem, []).append(note)

    for group in by_stem.values():
        by_pitch: dict[int, list[NoteEvent]] = {}
        for note in group:
            by_pitch.setdefault(note.pitch, []).append(note)
        for note in group:
            if note.rejected:
                continue
            best: NoteEvent | None = None
            best_ratio = 0.0
            for interval in SUBHARMONIC_INTERVALS:
                for sub in by_pitch.get(note.pitch - interval, ()):
                    if sub.rejected or sub.energy_db is None or note.energy_db is None:
                        continue
                    if abs(sub.start - note.start) > config.same_onset_s:
                        continue
                    if sub.end < note.start:
                        continue
                    ratio = 10.0 ** ((sub.energy_db - note.energy_db) / 10.0)
                    if ratio > best_ratio:
                        best, best_ratio = sub, ratio
            if best is None:
                continue
            note.harmonic_ratio = round(max(note.harmonic_ratio, best_ratio), 4)
            lead_db = best.energy_db - note.energy_db
            if best_ratio < config.harmonic_ratio or lead_db < config.harmonic_db_margin:
                continue
            _reject(note, f"{REASON_HARMONIC}{best.pitch}")
    return list(notes)


# --- confidence -----------------------------------------------------------------


def assign_confidence(
    notes: Sequence[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
) -> list[NoteEvent]:
    """Give every note a confidence built from what was actually measured.

    The base is the transcriber's own certainty (the classifier margin for drums,
    the model's 1.0/0.5 for melodic notes, halved again by the M4 register flag).
    M5 then multiplies in the evidence it owns:

    * a sub-harmonic almost strong enough to call the note a ghost costs up to
      half of the confidence — a note at the very edge of the harmonic rule is a
      note to look at, not to trust;
    * a duplicate that was won by a wide margin is *more* trustworthy, a narrow
      win less.

    Notes below :attr:`ConflictSettings.min_confidence` are not removed: they are
    flagged ``low_confidence`` and exported, which is what PLAN.md section 2 asks
    for ("в DAW можно было фильтровать уверенные и спорные").
    """
    settings = settings or Settings()
    config = conflicts or settings.conflicts
    for note in notes:
        if note.model_confidence is None:
            note.model_confidence = 1.0 if note.confidence <= 0.0 else note.confidence
        if note.rejected:
            note.confidence = 0.0
            continue
        confidence = note.model_confidence
        if note.harmonic_ratio > 0.0 and config.harmonic_ratio > 0.0:
            share = min(1.0, note.harmonic_ratio / config.harmonic_ratio)
            confidence *= 1.0 - 0.5 * share
        if note.duplicate_margin_db is not None:
            extra = max(0.0, note.duplicate_margin_db - config.energy_margin_db)
            confidence *= min(1.0, 0.75 + 0.05 * extra)
        note.confidence = round(min(1.0, max(0.01, confidence)), 4)
        if note.confidence < config.min_confidence:
            _add_flag(note, FLAG_LOW_CONFIDENCE)
    return list(notes)


# --- orchestration --------------------------------------------------------------


def refine_notes(
    notes: Sequence[NoteEvent],
    settings: Settings | None = None,
    *,
    conflicts: ConflictSettings | None = None,
    audio: AudioMap | None = None,
    stems: Mapping[str, Path] | None = None,
    progress: Any = None,
) -> list[NoteEvent]:
    """Run the whole M5 stage: measure, de-duplicate, de-ghost, calibrate, score.

    ``audio`` or ``stems`` must point at the separated wav files for the
    measurement to happen; without them the stage still resolves nothing and
    leaves M4's velocities alone, instead of guessing.  ``progress`` is the usual
    ``callback(message)`` with Russian stage messages.
    """
    settings = settings or Settings()
    config = conflicts or settings.conflicts
    _emit(progress, "M5: измерение энергии в полосе каждой ноты")
    measure_attack_energy(notes, settings, audio=audio, stems=stems, progress=progress)
    _emit(progress, "M5: отсев нот, которых нет в аудио")
    reject_weak_stem_notes(notes, settings, conflicts=config)
    _emit(progress, "M5: резолвер дублей между стемами")
    resolve_conflicts(notes, settings, conflicts=config)
    _emit(progress, "M5: фильтр гармонических призраков")
    filter_harmonics(notes, settings, conflicts=config)
    _emit(progress, "M5: калибровка velocity по перцентилям песни")
    apply_velocity_calibration(notes, settings)
    _emit(progress, "M5: confidence на каждую ноту")
    assign_confidence(notes, settings, conflicts=config)
    return list(notes)


def refine_stats(notes: Sequence[NoteEvent]) -> dict[str, Any]:
    """Count what M5 did, per stem and in total, for ``refine.json`` and the CLI."""
    per_stem: dict[str, list[NoteEvent]] = {}
    for note in notes:
        per_stem.setdefault(note.stem, []).append(note)
    stems: dict[str, Any] = {}
    totals = {"total": 0, "accepted": 0, "weak_in_stem": 0, "duplicate": 0, "harmonic": 0,
              "earlier_stages": 0, "ambiguous": 0, "low_confidence": 0}
    for stem, group in sorted(per_stem.items()):
        accepted = [note for note in group if not note.rejected]
        weak = _count_reason(group, REASON_WEAK_IN_STEM)
        duplicates = _count_reason(group, REASON_DUPLICATE)
        harmonics = _count_reason(group, REASON_HARMONIC)
        earlier = sum(
            1
            for note in group
            if note.rejected
            and not note.reject_reason.startswith(
                (REASON_DUPLICATE, REASON_HARMONIC, REASON_WEAK_IN_STEM)
            )
        )
        ambiguous = sum(1 for note in accepted if FLAG_AMBIGUOUS_DUPLICATE in note.flags)
        doubtful = sum(1 for note in accepted if FLAG_LOW_CONFIDENCE in note.flags)
        velocities = sorted(note.velocity for note in accepted)
        energies = sorted(note.energy_db for note in accepted if note.energy_db is not None)
        stems[stem] = {
            "notes": {"total": len(group), "accepted": len(accepted),
                      "rejected_weak_in_stem": weak,
                      "rejected_duplicate": duplicates,
                      "rejected_harmonic": harmonics,
                      "rejected_earlier_stages": earlier},
            "ambiguous": ambiguous,
            "low_confidence": doubtful,
            "velocity": {
                "min": velocities[0] if velocities else None,
                "median": velocities[len(velocities) // 2] if velocities else None,
                "max": velocities[-1] if velocities else None,
                "distinct": len(set(velocities)),
            },
            "energy_db": {
                "min": round(energies[0], 2) if energies else None,
                "max": round(energies[-1], 2) if energies else None,
            },
        }
        totals["total"] += len(group)
        totals["accepted"] += len(accepted)
        totals["weak_in_stem"] += weak
        totals["duplicate"] += duplicates
        totals["harmonic"] += harmonics
        totals["earlier_stages"] += earlier
        totals["ambiguous"] += ambiguous
        totals["low_confidence"] += doubtful
    return {"stems": stems, "total": totals}


def stem_paths(separation: Any) -> dict[str, Path]:
    """``{stem name: wav path}`` from a :class:`~sunomidi_stemscribe.separation.SeparationResult`."""
    paths: dict[str, Path] = {}
    for stem in getattr(separation, "stems", ()):  # duck-typed to stay import-light
        if getattr(stem, "path", None) is not None:
            paths[stem.name] = Path(stem.path)
    return paths


# --- internals ------------------------------------------------------------------


def _curves_for(
    notes: Sequence[NoteEvent],
    settings: VelocitySettings,
) -> dict[str, VelocityCurve]:
    """Per-stem curves for already-measured notes (no measurement here)."""
    grouped: dict[str, list[float]] = {}
    for note in notes:
        if note.rejected or note.energy_db is None or _is_percussion(note):
            continue
        grouped.setdefault(note.stem, []).append(note.energy_db)
    return {stem: build_curve(values, settings) for stem, values in grouped.items()}


def _is_percussion(note: NoteEvent) -> bool:
    """Whether ``note`` is a drum hit rather than a pitched note."""
    return note.stem in PERCUSSION_STEMS


def _stem_audio(
    stem: str,
    audio: AudioMap | None,
    stems: Mapping[str, Path] | None,
) -> tuple[Any, int] | None:
    """Samples and sample rate for ``stem``, in memory or read from its wav."""
    if audio is not None and stem in audio:
        samples, sample_rate = audio[stem]
        return samples, int(sample_rate)
    if stems is not None and stem in stems:
        path = Path(stems[stem])
        if path.exists():
            return _load_audio(path)
    return None


def _load_audio(path: Path) -> tuple[Any, int]:
    """Decode a stem to mono float at its own sample rate."""
    librosa = _librosa()
    samples, sample_rate = librosa.load(str(path), sr=None, mono=True)
    return samples, int(sample_rate)


def _energy_or_zero(energy: float | None) -> float:
    """``None`` (unmeasured) is treated as the bottom of the scale."""
    return 0.0 if energy is None else float(energy)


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


def _mark_ambiguous(note: NoteEvent, config: ConflictSettings) -> None:
    """Flag a duplicate the energy test could not decide and damp its confidence."""
    _add_flag(note, FLAG_AMBIGUOUS_DUPLICATE)
    if note.model_confidence is None:
        note.model_confidence = note.confidence
    base = note.model_confidence if note.model_confidence > 0 else 1.0
    note.confidence = round(min(base, config.ambiguous_confidence), 4)


def _add_flag(note: NoteEvent, flag: str) -> None:
    """Add a flag once, keeping the tuple order stable for the sidecar."""
    if flag not in note.flags:
        note.flags = (*note.flags, flag)


def _reject(note: NoteEvent, reason: str) -> None:
    """Mark ``note`` as dropped by M5, keeping the first reason."""
    note.rejected = True
    note.reject_reason = reason
    note.confidence = 0.0


def _count_reason(notes: Sequence[NoteEvent], prefix: str) -> int:
    """How many notes were rejected with a reason starting with ``prefix``."""
    return sum(1 for note in notes if note.rejected and note.reject_reason.startswith(prefix))


def _numpy() -> Any:
    """Import numpy or explain how to install it."""
    try:
        import numpy  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - numpy ships with the extra
        raise RuntimeError(
            "numpy не установлен: velocity и конфликты невозможны, "
            "установите зависимости: pip install -e .[analysis]"
        ) from exc
    return numpy


def _librosa() -> Any:
    """Import librosa or explain how to install it."""
    try:
        import librosa  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - librosa ships with the extra
        raise RuntimeError(
            "librosa не установлен: чтение стемов невозможно, "
            "установите зависимости: pip install -e .[analysis]"
        ) from exc
    return librosa


def _emit(progress: Any, message: str) -> None:
    """Call ``progress`` if any; keeps the call sites one-liners."""
    if progress is not None:
        progress(message)
