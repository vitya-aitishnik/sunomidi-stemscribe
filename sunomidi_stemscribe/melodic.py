"""Stage 3b — melodic stems to MIDI (M4).

basic-pitch runs here through **ONNX**, not TensorFlow: ``basic-pitch`` 0.4.0
declares ``tensorflow<2.15.1`` in its metadata and has no wheels for Python 3.12,
so the package is installed with ``--no-deps`` next to ``onnxruntime`` and the
230 KB ``nmp.onnx`` model that ships inside the package is used directly
(``docs/model-notes.md`` §3).

The model alone is not a bass part.  basic-pitch is an 88-key piano model: on a
real demucs stem it reports several voices at once, because the second harmonic
of the played note and whatever leaked in from the guitar look exactly like
extra notes.  Measured on ``testdata/sample.mp3``, the raw bass output was 374
notes with 145 pairwise overlaps and 16 notes above C4 — none of them played on
a bass.  Four rules turn that into a playable line, in this order:

1. **short notes** — anything under ``min_note_s`` (50 ms) is model debris;
2. **register** — a bass note above C4 (or below E1) stays in the track but
   carries the ``above_register`` flag, so nothing is silently deleted;
3. **monophony** — one note at a time: same-onset duplicates keep the louder
   (lower pitch on a tie), a note held into the next attack is cut at that
   attack, a fragment inside a longer note is dropped, and consecutive
   same-pitch fragments are merged back into one note;
4. **velocity** — the model's own ``amplitude`` goes through the song's p5..p95
   onto ``min_velocity..max_velocity`` (:func:`sunomidi_stemscribe.velocity.
   velocity_from_percentiles`), because ``127 * amplitude`` is a loudness guess,
   not an attack.

Vocals are not transcribed at all: the owner sings them himself, and the
``vocals`` stem only exists so that it can be subtracted (PLAN.md, intro).

Heavy imports stay inside the functions, so ``sunomidi_stemscribe --help`` still starts
on a bare interpreter and the tests never load a model.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .config import MIDI_TICKS_PER_BEAT, MelodicSettings, Settings, VelocitySettings
from .errors import TranscriptionError
from .export import program_for
from .separation import Stem
from .transcription import NoteEvent
from .velocity import velocity_from_percentiles

ProgressCallback = Callable[[str], None]

#: Flags a note can carry instead of being dropped.
FLAG_ABOVE_REGISTER: Final[str] = "above_register"
FLAG_BELOW_REGISTER: Final[str] = "below_register"

#: Reject reasons, kept in the sidecar so M5 can see what M4 removed.
REASON_SHORT: Final[str] = "short"
REASON_SAME_ONSET: Final[str] = "mono:same-onset"
REASON_INSIDE: Final[str] = "mono:inside"
REASON_CUT_SHORT: Final[str] = "mono:cut-short"
REASON_FRAGMENT: Final[str] = "mono:fragment"

#: A raw model note: ``(start_s, end_s, pitch, amplitude)``.
RawNote = tuple[float, float, int, float]

#: ``(audio_path) -> raw notes``; the tests inject a fake with this signature.
Predictor = Callable[[Path], Sequence[Sequence[Any]]]

_EPS: Final[float] = 1e-6


# --- data ---------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class MelodicSummary:
    """What one melodic stem produced, for the CLI, the sidecar and the report."""

    stem: str
    #: notes the model reported, before the M4 rules.
    total: int
    #: notes that survived every rule.
    accepted: int
    dropped_short: int
    dropped_overlap: int
    dropped_fragment: int
    #: accepted notes outside the stem's register (kept, but flagged).
    flagged: int
    pitch_min: int | None = None
    pitch_max: int | None = None
    #: the stem's allowed pitch range, when it has one.
    register: tuple[int, int] | None = None
    #: accepted notes that fall inside :attr:`register`.
    in_register: int = 0
    velocity_min: int | None = None
    velocity_median: int | None = None
    velocity_max: int | None = None
    #: how many different velocities the track uses — the "alive" indicator.
    distinct_velocities: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for ``meta.json`` and the JSON report."""
        return {
            "stem": self.stem,
            "notes": {"model": self.total, "accepted": self.accepted,
                      "dropped_short": self.dropped_short,
                      "dropped_overlap": self.dropped_overlap,
                      "dropped_fragment": self.dropped_fragment,
                      "flagged_out_of_register": self.flagged},
            "pitch": {"min": self.pitch_min, "max": self.pitch_max,
                      "register": list(self.register) if self.register else None,
                      "in_register": self.in_register},
            "velocity": {"min": self.velocity_min, "median": self.velocity_median,
                         "max": self.velocity_max, "distinct": self.distinct_velocities},
        }


# --- public API ---------------------------------------------------------------


def transcribe_melodic_stem(
    stem: Stem,
    settings: Settings,
    *,
    monophonic: bool,
    progress: ProgressCallback | None = None,
    predictor: Predictor | None = None,
) -> list[NoteEvent]:
    """Transcribe one melodic stem and apply the M4 rules.

    Parameters
    ----------
    stem:
        Separated stem with a readable wav at ``stem.path``.
    settings:
        Pipeline settings; the rules read :attr:`Settings.melodic`, the velocity
        range :attr:`Settings.velocity`.
    monophonic:
        ``True`` for bass and lead lines — the one-note-at-a-time rule is then
        enforced.  ``False`` for polyphonic stems (``other``, ``piano``,
        ``guitar``), which keep their chords.
    progress:
        Optional ``callback(message)`` with Russian stage messages.
    predictor:
        Model callable ``(path) -> raw notes``; ``None`` loads basic-pitch.

    Returns
    -------
    list[NoteEvent]
        Notes sorted by start, rejected ones included with a reason, flagged
        notes marked in :attr:`NoteEvent.flags`.
    """
    if stem.path is None:
        raise TranscriptionError(
            f"у стема {stem.name!r} нет файла: нечего транскрибировать",
            hint="сначала запустите разделение: sunomidi_stemscribe stems <файл>",
        )
    run = predictor or build_predictor(settings.melodic)
    _emit(progress, f"{stem.name}: basic-pitch по {Path(stem.path).name}")
    notes = predict_notes(Path(stem.path), settings.melodic, stem=stem.name, predictor=run)
    if not notes:
        _emit(progress, f"{stem.name}: нот не найдено, дорожка будет пустой")
        return []
    _emit(progress, f"{stem.name}: {len(notes)} нот от модели, применяю правила M4")
    notes = drop_short_notes(notes, settings.melodic.min_note_s)
    notes = flag_register(notes, stem.name, settings.melodic)
    if monophonic:
        notes = enforce_monophony(notes, settings.melodic)
    else:
        notes = sort_notes(notes)
    notes = merge_fragments(notes, settings.melodic)
    calibrate_velocities(notes, settings.velocity)
    summary = summarize(notes, stem.name, register=settings.melodic.register_of(stem.name))
    _emit(
        progress,
        f"{stem.name}: {summary.accepted} нот, диапазон "
        f"{pitch_name(summary.pitch_min)}–{pitch_name(summary.pitch_max)}, "
        f"velocity {summary.velocity_min}–{summary.velocity_max}",
    )
    return notes


def predict_notes(
    path: Path,
    settings: MelodicSettings,
    *,
    stem: str = "",
    predictor: Predictor | None = None,
) -> list[NoteEvent]:
    """Run the model on ``path`` and return its notes as :class:`NoteEvent`s.

    Nothing is filtered here: no shortest-note limit beyond what the model itself
    applies, no monophony, no calibration.  The raw ``amplitude`` is kept in
    :attr:`NoteEvent.amplitude`, because it is the only dynamic information the
    model gives us and M4 velocity is derived from it.
    """
    run = predictor or build_predictor(settings)
    try:
        raw = list(run(path))
    except TranscriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - onnxruntime/soundfile raise many types
        raise TranscriptionError(
            f"basic-pitch не смог прочитать {Path(path).name}: {_first_line(exc)}",
            hint="стем должен быть wav; пересоберите его командой sunomidi_stemscribe stems",
        ) from exc
    notes = [
        NoteEvent(
            pitch=int(event[2]),
            start=float(event[0]),
            end=float(event[1]),
            velocity=0,
            confidence=1.0,
            stem=stem,
            amplitude=float(event[3]),
        )
        for event in raw
    ]
    return sort_notes(notes)


def build_predictor(settings: MelodicSettings) -> Predictor:
    """Load basic-pitch once and return a callable that runs it on a file.

    ONNX is the shipped path; the package prints its TensorFlow/CoreML warnings
    at import time, which is why the import happens here and not at module scope.
    Its own ``Predicting MIDI for ...`` line is pushed to stderr so that
    ``sunomidi_stemscribe melodic`` keeps stdout for file paths.
    """

    def run(path: Path) -> Sequence[Sequence[Any]]:
        try:
            from basic_pitch import ICASSP_2022_MODEL_PATH  # noqa: PLC0415
            from basic_pitch.inference import predict  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - part of the extra
            raise TranscriptionError(
                "basic-pitch не установлен: мелодические стемы не транскрибируются",
                hint="установите зависимости: pip install -e .[transcription]",
            ) from exc
        with contextlib.redirect_stdout(sys.stderr):
            _model_output, _midi, note_events = predict(
                Path(path),
                ICASSP_2022_MODEL_PATH,
                onset_threshold=settings.onset_threshold,
                frame_threshold=settings.frame_threshold,
                minimum_note_length=settings.min_note_s * 1000.0,
            )
        return note_events

    return run


def sort_notes(notes: Sequence[NoteEvent]) -> list[NoteEvent]:
    """Sort by start time, then by pitch; the model returns them backwards."""
    return sorted(notes, key=lambda note: (round(note.start, 6), note.pitch, note.end))


def drop_short_notes(notes: Sequence[NoteEvent], min_note_s: float) -> list[NoteEvent]:
    """Mark notes shorter than ``min_note_s`` as rejected (``short``).

    basic-pitch is asked for notes down to ``min_note_s`` already, but its
    minimum-length filter works on frames, so a few sub-50 ms stubs still slip
    through around a hard attack.  Those are not playing: they are debris the
    model emits while the envelope settles.
    """
    for note in notes:
        if not note.rejected and note.end - note.start < min_note_s - _EPS:
            _reject(note, REASON_SHORT)
    return list(notes)


def flag_register(
    notes: Sequence[NoteEvent],
    stem: str,
    settings: MelodicSettings,
) -> list[NoteEvent]:
    """Flag accepted notes outside the stem's register, without dropping them.

    PLAN.md M4 is done "when the bass track has no notes above C4 without a
    flag": the owner wants to *see* the ghosts and decide, so the note stays in
    the MIDI and only the sidecar changes.  The flag also halves the note's
    confidence, which is what M5's confidence filter and the DAW colouring read.
    """
    register = settings.register_of(stem)
    if register is None or not settings.flag_out_of_register:
        return list(notes)
    low, high = register
    for note in notes:
        if note.rejected:
            continue
        if note.pitch > high:
            _flag(note, FLAG_ABOVE_REGISTER)
        elif note.pitch < low:
            _flag(note, FLAG_BELOW_REGISTER)
    return list(notes)


def enforce_monophony(
    notes: Sequence[NoteEvent],
    settings: MelodicSettings,
    *,
    same_onset_s: float | None = None,
    min_note_s: float | None = None,
) -> list[NoteEvent]:
    """Make the track play one note at a time (bass, lead, any mono stem).

    Four situations, decided per note in start order:

    * ``start >= previous.end`` — nothing to do, accept;
    * starts within ``same_onset_s`` of the previous note — one attack seen as
      two pitches (the fundamental and its octave).  The louder wins, and on a
      tie the *lower* pitch wins, because the fundamental is the real note;
    * the note ends inside the previous one — a fragment of a note already
      playing, drop the fragment;
    * a real overlap into a later attack — the new attack ends the previous
      note, so its ``end`` is cut there.  If less than ``min_note_s`` would be
      left, the two notes are fighting for the same slot: the louder survives.

    Rejected notes stay in the list with ``reject_reason`` set, so the count of
    removed notes is visible in ``meta.json`` instead of vanishing.
    """
    same = settings.same_onset_s if same_onset_s is None else same_onset_s
    shortest = settings.min_note_s if min_note_s is None else min_note_s
    accepted = sort_notes([note for note in notes if not note.rejected])
    kept: list[NoteEvent] = []
    for note in accepted:
        if not kept:
            kept.append(note)
            continue
        previous = kept[-1]
        if note.start >= previous.end - _EPS:
            kept.append(note)
            continue
        if abs(note.start - previous.start) <= same:
            winner, loser = _stronger(note, previous)
            _reject(loser, REASON_SAME_ONSET)
            if winner is note:
                kept[-1] = note
            continue
        if note.end <= previous.end + _EPS:
            _reject(note, REASON_INSIDE)
            continue
        if note.start - previous.start < shortest:
            winner, loser = _stronger(note, previous)
            _reject(loser, REASON_CUT_SHORT)
            if winner is note:
                kept[-1] = note
            continue
        previous.end = note.start
        kept.append(note)
    return sort_notes(list(notes))


def merge_fragments(notes: Sequence[NoteEvent], settings: MelodicSettings) -> list[NoteEvent]:
    """Join consecutive same-pitch fragments the model split apart.

    A held bass note is often reported as two or three pieces a few milliseconds
    apart, because the pitch contour dips.  Two accepted notes of the same pitch
    separated by no more than ``same_onset_s`` are one note: the first is
    extended to the second's end and the second is dropped as
    ``mono:fragment``.  A re-articulated note leaves a gap and stays two notes.
    """
    accepted = sort_notes([note for note in notes if not note.rejected])
    for previous, note in zip(accepted, accepted[1:]):
        if previous.rejected or note.rejected:
            continue
        if note.pitch != previous.pitch:
            continue
        if note.start - previous.end > settings.same_onset_s:
            continue
        previous.end = max(previous.end, note.end)
        _reject(note, REASON_FRAGMENT)
    return sort_notes(list(notes))


def calibrate_velocities(notes: Sequence[NoteEvent], settings: VelocitySettings) -> None:
    """Rewrite ``velocity`` from the model amplitude, calibrated per song.

    Only accepted notes take part: rejected debris and out-of-register ghosts
    would drag the percentiles around and the surviving notes would lose their
    dynamics.  Flagged notes are calibrated together with the normal ones — the
    flag is a marker, not an exclusion.
    """
    live = [note for note in notes if not note.rejected]
    velocities = velocity_from_percentiles([note.amplitude for note in live], settings)
    for note, velocity in zip(live, velocities, strict=True):
        note.velocity = velocity


def summarize(
    notes: Sequence[NoteEvent],
    stem: str,
    register: tuple[int, int] | None = None,
) -> MelodicSummary:
    """Count and describe one stem's notes for the CLI and ``meta.json``.

    ``register`` (E1..C4 for bass) is passed in so the summary can say how many
    accepted notes actually live in the instrument's range — the pitch min/max
    are taken over *all* accepted notes, flagged ghosts included, because that is
    what the MIDI file contains.
    """
    total = len(notes)
    accepted = [note for note in notes if not note.rejected]
    pitches = [note.pitch for note in accepted]
    velocities = sorted(note.velocity for note in accepted)
    in_register = len(accepted)
    if register is not None:
        low, high = register
        in_register = sum(1 for pitch in pitches if low <= pitch <= high)
    return MelodicSummary(
        stem=stem,
        total=total,
        accepted=len(accepted),
        dropped_short=sum(1 for note in notes if note.reject_reason == REASON_SHORT),
        dropped_overlap=sum(
            1
            for note in notes
            if note.reject_reason in {REASON_SAME_ONSET, REASON_INSIDE, REASON_CUT_SHORT}
        ),
        dropped_fragment=sum(1 for note in notes if note.reject_reason == REASON_FRAGMENT),
        flagged=sum(1 for note in accepted if note.flags),
        pitch_min=min(pitches) if pitches else None,
        pitch_max=max(pitches) if pitches else None,
        register=register,
        in_register=in_register,
        velocity_min=velocities[0] if velocities else None,
        velocity_median=velocities[len(velocities) // 2] if velocities else None,
        velocity_max=velocities[-1] if velocities else None,
        distinct_velocities=len(set(velocities)),
    )


def write_melodic_midi(
    notes: Sequence[NoteEvent],
    path: Path | str,
    *,
    bpm: float = 120.0,
    program: int | None = None,
    name: str = "",
) -> Path:
    """Write ``notes`` as one melodic track and return the file path.

    Melodic tracks are not drum tracks: no channel 9, and the General MIDI
    program comes from :func:`sunomidi_stemscribe.export.program_for` so that M6 and the
    per-stem files agree — including the ``.acc``/``.lead`` halves of a stem
    divided by ``--split-duration``.  Rejected notes are skipped, flagged ones
    are not — a flagged note is one the owner should look at, not one to hide.
    """
    pretty_midi = _pretty_midi()
    midi = pretty_midi.PrettyMIDI(
        resolution=MIDI_TICKS_PER_BEAT,
        initial_tempo=float(bpm) if bpm > 0 else 120.0,
    )
    instrument = pretty_midi.Instrument(
        program=program_for(name) if program is None else int(program),
        is_drum=False,
        name=name or "melodic",
    )
    for note in notes:
        if note.rejected:
            continue
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(min(127, max(1, note.velocity))),
                pitch=int(min(127, max(0, note.pitch))),
                start=float(max(0.0, note.start)),
                end=float(max(note.end, note.start + 0.01)),
            )
        )
    midi.instruments.append(instrument)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(target))
    return target


def write_melodic_notes_json(
    notes: Sequence[NoteEvent],
    path: Path | str,
    *,
    summary: MelodicSummary | None = None,
    bpm: float = 0.0,
    model: str = "",
) -> Path:
    """Write the per-note sidecar next to the ``.mid`` and return its path.

    The MIDI file can hold a pitch, a velocity and a length — nothing else.  The
    M4 flags (``above_register``), the confidence and the raw model amplitude
    would be lost, and then "no note above C4 without a flag" would be a claim
    without evidence.  So every note goes to ``<stem>.notes.json``, rejected ones
    included with their reason, and M5/M6 can read it without re-running a model.
    """
    payload = {
        "stem": notes[0].stem if notes else "",
        "model": model,
        "bpm": round(float(bpm), 3),
        "summary": summary.as_dict() if summary is not None else None,
        "notes": [
            {
                "pitch": note.pitch,
                "start": round(note.start, 4),
                "end": round(note.end, 4),
                "velocity": note.velocity,
                "amplitude": round(note.amplitude, 4),
                "confidence": note.confidence,
                "energy_db": None if note.energy_db is None else round(note.energy_db, 2),
                "duplicate_margin_db": (
                    None
                    if note.duplicate_margin_db is None
                    else round(note.duplicate_margin_db, 2)
                ),
                "harmonic_ratio": round(note.harmonic_ratio, 4),
                "flags": list(note.flags),
                "rejected": note.rejected,
                "reason": note.reject_reason,
            }
            for note in notes
        ],
    }
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return target


# --- internals ----------------------------------------------------------------


def _stronger(left: NoteEvent, right: NoteEvent) -> tuple[NoteEvent, NoteEvent]:
    """Return ``(winner, loser)`` for two notes claiming the same slot.

    Louder amplitude wins; on a tie the lower pitch wins, because a harmonic
    sits above its fundamental and never below it.
    """
    if left.amplitude > right.amplitude:
        return left, right
    if right.amplitude > left.amplitude:
        return right, left
    return (left, right) if left.pitch <= right.pitch else (right, left)


def _reject(note: NoteEvent, reason: str) -> None:
    """Mark ``note`` as dropped by the M4 rules, keeping the first reason."""
    note.rejected = True
    note.reject_reason = reason
    note.confidence = 0.0


def _flag(note: NoteEvent, flag: str) -> None:
    """Add a flag to an accepted note and damp its confidence."""
    if flag in note.flags:
        return
    note.flags = (*note.flags, flag)
    note.confidence = round(note.confidence * 0.5, 4)


def pitch_name(pitch: int | None) -> str:
    """Scientific pitch name for a MIDI number, for the progress messages."""
    if pitch is None:
        return "—"
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


def _first_line(exc: BaseException) -> str:
    """First line of an exception message, for compact user-facing errors."""
    text = str(exc).strip().splitlines()
    return text[0] if text else exc.__class__.__name__


def _pretty_midi() -> Any:
    """Import pretty_midi or explain how to install it."""
    try:
        import pretty_midi  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - part of the transcription extra
        raise TranscriptionError(
            "pretty_midi не установлен: экспорт мелодии в MIDI невозможен",
            hint="установите зависимости: pip install -e .[transcription]",
        ) from exc
    return pretty_midi


def _emit(progress: ProgressCallback | None, message: str) -> None:
    """Call ``progress`` if any; keeps the call sites one-liners."""
    if progress is not None:
        progress(message)
