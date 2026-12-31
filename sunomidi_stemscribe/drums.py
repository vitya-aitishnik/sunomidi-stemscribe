"""Stage 3a — drums to MIDI (M3).

No drum-splitting model is used: LarsNet ships no code licence and CC BY-NC
weights, drumsep has no hi-hat at all (``docs/model-notes.md`` §6).  The
``drums`` stem is therefore analysed directly, in three steps:

* **onsets** — ``librosa.onset.onset_detect`` on the spectral-flux envelope with
  ``backtrack=True``, so a hit is dated at the attack and not where the
  envelope peaks (the difference is a whole 5–20 ms, enough to smear a groove);
* **classification** — every onset is described by the energy shares of four
  bands (kick 30–150 Hz, body 150–1500 Hz, middle 1500–6000 Hz, air 6–16 kHz),
  the spectral centroid and the spectral flatness of the body band, then scored
  for kick / snare / hi-hat; the winner's margin over the runner-up is the
  confidence written to the sidecar;
* **velocity** — the peak of the attack window, mapped through the song's own
  p5..p95 range onto ``min_velocity..max_velocity``, so a compressed mix still
  yields a lively range instead of "all notes at 90".

Note lengths are nominal (a drum hit is an event, not a held note): 100 ms for
kick and snare, 60 ms for a closed hat and 250 ms for an open one.

Output goes through pretty_midi onto channel 9 with the General MIDI percussion
map (36 kick, 38 snare, 42 closed hat, 46 open hat); ``write_drum_midi`` is the
only writer here, and the M6 export reuses it for the drum track.

Heavy imports (numpy, librosa, pretty_midi) happen inside the functions, so
``sunomidi_stemscribe --help`` still starts on a bare interpreter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .config import MIDI_TICKS_PER_BEAT, DrumSettings, Settings, VelocitySettings
from .errors import TranscriptionError
from .separation import Stem
from .transcription import NoteEvent
from .velocity import velocity_from_percentiles

ProgressCallback = Callable[[str], None]

# --- General MIDI percussion map ------------------------------------------------

GM_KICK: Final[int] = 36
GM_SNARE: Final[int] = 38
GM_CLOSED_HAT: Final[int] = 42
GM_OPEN_HAT: Final[int] = 46
GM_LOW_TOM: Final[int] = 45
GM_MID_TOM: Final[int] = 47
GM_HIGH_TOM: Final[int] = 50
GM_CRASH: Final[int] = 49
GM_RIDE: Final[int] = 51

#: Hit kind -> GM note. Toms and cymbals are here for the M5/StemGMD upgrade;
#: the M3 classifier only emits kick, snare and the two hats.
DRUM_NOTES: Final[dict[str, int]] = {
    "kick": GM_KICK,
    "snare": GM_SNARE,
    "hihat": GM_CLOSED_HAT,
    "open_hihat": GM_OPEN_HAT,
    "low_tom": GM_LOW_TOM,
    "mid_tom": GM_MID_TOM,
    "high_tom": GM_HIGH_TOM,
    "crash": GM_CRASH,
    "ride": GM_RIDE,
}

#: GM note -> hit kind, for the CLI summary and the tests.
DRUM_KINDS: Final[dict[int, str]] = {note: kind for kind, note in DRUM_NOTES.items()}

#: ADTOF играет по всей GM-карте: 35 — та же бочка, что 36, а 44 — педальный хэт.
#: Без этих двух строк сводка печатала «note35» и «note44», и бочка пропадала
#: из отчёта, хотя в MIDI она есть.
DRUM_KINDS.setdefault(35, "kick")  # acoustic bass drum
DRUM_KINDS.setdefault(44, "hihat")  # pedal hi-hat

#: Nominal note length per kind, in seconds.
NOTE_DURATIONS: Final[dict[str, float]] = {
    "kick": 0.10,
    "snare": 0.10,
    "hihat": 0.06,
    "open_hihat": 0.25,
    "low_tom": 0.15,
    "mid_tom": 0.15,
    "high_tom": 0.15,
    "crash": 0.40,
    "ride": 0.30,
}

#: Name of the MIDI file this stage writes next to ``meta.json``.
DRUM_MIDI_NAME: Final[str] = "drums.mid"

#: Channel 9 (zero-based), the GM percussion channel.
DRUM_CHANNEL: Final[int] = 9


# --- data ---------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class HitFeatures:
    """What the analyser measured on one onset.

    All shares are fractions of the summed magnitude spectrum inside the four
    bands, so they add up to 1 and are independent of the hit's loudness —
    which is what makes them comparable across a whole song.
    """

    start: float
    kick_share: float
    body_share: float
    mid_share: float
    high_share: float
    #: energy-weighted mean frequency of the attack, in Hz.
    centroid_hz: float
    #: geometric/arithmetic mean ratio of the body band: 1 is white noise.
    flatness: float
    #: peak absolute amplitude of the attack window, in ``0..1``.
    peak: float
    #: time in seconds for the air band to fall to ``decay_ratio`` of its peak;
    #: only measured when open hats are detected, else ``0.0``.
    decay_s: float = 0.0


@dataclass(slots=True)
class DrumHit:
    """One detected drum hit, before it becomes a MIDI note."""

    kind: str
    start: float
    velocity: int
    confidence: float
    features: HitFeatures

    @property
    def pitch(self) -> int:
        """General MIDI note of this kind."""
        return DRUM_NOTES[self.kind]

    @property
    def duration(self) -> float:
        """Nominal length of the hit in seconds."""
        return NOTE_DURATIONS.get(self.kind, 0.10)

    @property
    def peak(self) -> float:
        """Attack peak the velocity is derived from."""
        return self.features.peak


# --- public API ---------------------------------------------------------------


def transcribe_drums(
    stem: Stem,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Turn a ``drums`` stem into :class:`~sunomidi_stemscribe.transcription.NoteEvent`s.

    Parameters
    ----------
    stem:
        The separated drums stem; ``stem.path`` must point at a readable wav.
    settings:
        Pipeline settings; the classifier reads :attr:`Settings.drums` and the
        velocity range from :attr:`Settings.velocity`.
    progress:
        Optional ``callback(message)`` with Russian stage messages.

    Returns
    -------
    list[NoteEvent]
        One event per hit, pitch from the GM drum map, ``velocity`` already
        calibrated over the song, ``confidence`` from the classifier margin.

    Raises
    ------
    TranscriptionError
        The stem has no file, the audio cannot be decoded, or librosa is
        missing.
    """
    if stem.path is None:
        raise TranscriptionError(
            f"у стема {stem.name!r} нет файла: барабаны не транскрибируются",
            hint="сначала запустите разделение: sunomidi_stemscribe stems <файл>",
        )
    _emit(progress, f"барабаны: чтение {Path(stem.path).name}")
    samples, sample_rate = _load_audio(Path(stem.path))
    hits = analyze_audio(samples, sample_rate, settings.drums, progress=progress)
    if not hits:
        _emit(progress, "барабаны: ударов не найдено, дорожка будет пустой")
        return []
    calibrate_velocities(hits, settings.velocity)
    _emit(progress, f"барабаны: {len(hits)} ударов, velocity по перцентилям песни")
    return [to_note_event(hit, stem=stem.name) for hit in hits]


def analyze_audio(
    samples: Any,
    sample_rate: int,
    settings: DrumSettings,
    *,
    progress: ProgressCallback | None = None,
) -> list[DrumHit]:
    """Detect, describe and classify every drum hit in ``samples``.

    ``samples`` is a mono float vector in ``-1..1``; the stem is analysed as one
    long spectrogram, which is what keeps a 3-minute song down to a couple of
    seconds of CPU time.  Velocities are *not* calibrated here — see
    :func:`calibrate_velocities`.
    """
    np, librosa = _numpy(), _librosa()
    if len(samples) == 0:
        return []

    hop = settings.hop_length
    magnitude = np.abs(librosa.stft(samples, n_fft=settings.n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=settings.n_fft)
    masks = band_masks(freqs, settings)

    _emit(progress, "барабаны: поиск атак (onset_detect, backtrack)")
    envelope = librosa.onset.onset_strength(y=samples, sr=sample_rate, hop_length=hop)
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=sample_rate,
        hop_length=hop,
        backtrack=True,
        units="frames",
        delta=settings.onset_delta,
        wait=settings.onset_wait,
    )
    if len(frames) == 0:
        return []

    fps = sample_rate / hop
    frame_times = librosa.frames_to_time(frames, sr=sample_rate, hop_length=hop)
    raw = [
        features_at(
            magnitude,
            freqs,
            int(frame),
            samples,
            sample_rate,
            settings,
            masks=masks,
            start=float(time_s),
            fps=fps,
        )
        for frame, time_s in zip(frames, frame_times)
    ]
    raw = _drop_bleed(raw, settings)

    _emit(progress, "барабаны: классификация kick/snare/hihat")
    hits: list[DrumHit] = []
    for features in raw:
        kind, confidence = classify(features, settings)
        kind = _hat_kind(kind, features, settings)
        hits.append(
            DrumHit(
                kind=kind,
                start=features.start,
                velocity=0,
                confidence=confidence,
                features=features,
            )
        )
    return _merge_close_hits(hits, settings.min_gap_s)


def features_at(
    magnitude: Any,
    freqs: Any,
    frame: int,
    samples: Any,
    sample_rate: int,
    settings: DrumSettings,
    *,
    masks: tuple[Any, ...] | None = None,
    start: float = 0.0,
    fps: float = 0.0,
) -> HitFeatures:
    """Measure the attack of the onset at ``frame`` of ``magnitude``.

    The attack spectrum is the sum of the STFT frames over
    ``settings.attack_window_s``: summing keeps the transient's full energy
    instead of picking one unlucky frame.  ``fps`` (frames per second) is only
    needed for the optional hat decay test.
    """
    np = _numpy()
    if masks is None:
        masks = band_masks(freqs, settings)
    _, body_mask, _, high_mask = masks

    span = max(
        1, int(round(settings.attack_window_s * (fps or sample_rate / settings.hop_length)))
    )
    window = magnitude[:, frame : frame + span]
    spectrum = window.sum(axis=1) if window.size else magnitude[:, frame]
    total = float(spectrum.sum()) + 1e-12

    shares = tuple(float(spectrum[mask].sum()) / total for mask in masks)
    centroid = float((freqs * spectrum).sum() / total)
    body = spectrum[body_mask] + 1e-12
    flatness = float(np.exp(np.log(body).mean()) / body.mean())

    peak = _attack_peak(samples, sample_rate, start, settings.peak_window_s)
    decay = 0.0
    if settings.detect_open_hats:
        decay = _band_decay(
            magnitude, high_mask, frame, settings, fps or sample_rate / settings.hop_length
        )

    return HitFeatures(
        start=start,
        kick_share=shares[0],
        body_share=shares[1],
        mid_share=shares[2],
        high_share=shares[3],
        centroid_hz=centroid,
        flatness=flatness,
        peak=peak,
        decay_s=decay,
    )


def band_masks(freqs: Any, settings: DrumSettings) -> tuple[Any, ...]:
    """Boolean masks selecting the kick, body, middle and air bands."""

    def mask(band: tuple[float, float]) -> Any:
        low, high = band
        return (freqs >= low) & (freqs < high)

    return tuple(mask(band) for band in (
        settings.kick_band, settings.body_band, settings.mid_band, settings.high_band,
    ))


def classify(features: HitFeatures, settings: DrumSettings) -> tuple[str, float]:
    """Score one attack as kick, snare or hi-hat and return ``(kind, confidence)``.

    Each class gets a vote in ``0..1`` built from measurements that are known to
    separate the pieces on a real stem:

    * **kick** — energy below 150 Hz, damped by a high centroid;
    * **snare** — noisy body band (flatness), a centroid around 1 kHz, and body
      energy to back it up;
    * **hi-hat** — high centroid and high flatness, nudged by the share of
      energy above 6 kHz.

    The confidence is ``winner / (winner + runner_up)``: 0.5 means "no idea",
    close to 1.0 means "only one class fits".  When every score is zero (a hit
    made of nothing but middle-band noise) the fallback is the largest band
    share with a confidence of 0.2 — better an honest low-confidence hit than a
    silent drop.
    """
    scores = _scores(features, settings)
    best_kind = max(scores, key=lambda kind: scores[kind])
    best = scores[best_kind]
    runner_up = max(value for kind, value in scores.items() if kind != best_kind)
    if best <= 1e-9:
        fallback = max(
            (("kick", features.kick_share), ("snare", features.body_share),
             ("hihat", features.mid_share + features.high_share)),
            key=lambda item: item[1],
        )[0]
        return fallback, 0.2
    return best_kind, best / (best + runner_up)


def calibrate_velocities(hits: list[DrumHit], settings: VelocitySettings) -> None:
    """Rewrite ``hit.velocity`` from the attack peak, calibrated per song.

    The peak goes through the song's own percentiles: p5 of the peaks becomes
    ``min_velocity``, p95 becomes ``max_velocity``, everything outside is
    clamped.  That is what keeps a quiet mix and a loud mix comparable, and it
    is why :mod:`sunomidi_stemscribe.velocity` (M5) can leave already-calibrated drum
    hits alone.  The arithmetic itself lives in
    :func:`sunomidi_stemscribe.velocity.velocity_from_percentiles`, shared with the M4
    melodic path.
    """
    if not hits:
        return
    velocities = velocity_from_percentiles([hit.peak for hit in hits], settings)
    for hit, velocity in zip(hits, velocities, strict=True):
        hit.velocity = velocity


def to_note_event(hit: DrumHit, *, stem: str = "drums") -> NoteEvent:
    """Convert a :class:`DrumHit` into the pipeline's note event."""
    return NoteEvent(
        pitch=hit.pitch,
        start=hit.start,
        end=hit.start + hit.duration,
        velocity=hit.velocity,
        confidence=round(hit.confidence, 4),
        stem=stem,
    )


def write_drum_midi(
    notes: list[NoteEvent],
    path: Path | str,
    *,
    bpm: float = 120.0,
) -> Path:
    """Write ``notes`` as a drum track and return the file path.

    The track is a GM percussion instrument (``is_drum=True``), so pretty_midi
    puts it on channel 9; ``bpm`` only sets the MIDI tempo for the bar ruler —
    the hit times are already in seconds and stay exact.  Rejected notes are
    skipped, so the M5 resolver can hand its output straight in.
    """
    pretty_midi = _pretty_midi()
    midi = pretty_midi.PrettyMIDI(
        resolution=MIDI_TICKS_PER_BEAT,
        initial_tempo=float(bpm) if bpm > 0 else 120.0,
    )
    instrument = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    for note in notes:
        if note.rejected:
            continue
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(min(127, max(1, note.velocity))),
                pitch=int(note.pitch),
                start=float(note.start),
                end=float(max(note.end, note.start + 0.01)),
            )
        )
    midi.instruments.append(instrument)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(target))
    return target


def drum_counts(notes: list[NoteEvent]) -> dict[str, int]:
    """Count notes per drum kind, for the CLI summary and ``meta.json``."""
    counts: dict[str, int] = {}
    for note in notes:
        if note.rejected:
            continue
        kind = DRUM_KINDS.get(note.pitch, f"note{note.pitch}")
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


# --- internals ----------------------------------------------------------------


def _scores(features: HitFeatures, settings: DrumSettings) -> dict[str, float]:
    """Per-class votes in ``0..1`` for one attack.

    Kick: the low band must carry real energy and the centroid must stay low.
    Snare: noisy body, centroid near 1 kHz, body energy present.
    Hat: high centroid, noisy spectrum, and air-band energy as a mild bonus.
    """
    kick = _clip01(features.kick_share / settings.kick_share_ref) * _clip01(
        (settings.kick_centroid_hz - features.centroid_hz) / settings.kick_centroid_hz
    )
    snare = (
        _clip01(features.flatness / settings.snare_flatness_ref)
        * _clip01(
            1.0
            - abs(features.centroid_hz - settings.snare_centroid_hz)
            / settings.snare_centroid_spread
        )
        * _clip01(features.body_share / settings.snare_body_ref)
    )
    hat = _clip01((features.centroid_hz - settings.hat_centroid_min_hz)
                  / settings.hat_centroid_span) * _clip01(
        features.flatness / settings.hat_flatness_ref
    )
    hat *= 0.5 + 0.5 * _clip01(features.high_share / settings.high_share_ref)
    return {"kick": kick, "snare": snare, "hihat": hat}


def _clip01(value: float) -> float:
    """Clamp ``value`` into ``0..1``."""
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _hat_kind(kind: str, features: HitFeatures, settings: DrumSettings) -> str:
    """Promote a long hi-hat to the open one, when that test is enabled.

    Only the hat is refined this way: the decay of the air band is meaningless
    for a kick or a snare, and on a leaked drum stem it is unreliable anyway,
    which is why :attr:`DrumSettings.detect_open_hats` ships disabled.
    """
    if kind != "hihat" or not settings.detect_open_hats:
        return kind
    return "open_hihat" if features.decay_s >= settings.open_hat_min_decay_s else kind


def _attack_peak(samples: Any, sample_rate: int, start: float, window_s: float) -> float:
    """Largest absolute sample in ``window_s`` after ``start`` (``0.0`` if none)."""
    np = _numpy()
    first = max(0, int(start * sample_rate))
    window = samples[first : first + max(1, int(window_s * sample_rate))]
    if len(window) == 0:
        return 0.0
    return float(np.abs(window).max())


def _band_decay(
    magnitude: Any,
    mask: Any,
    frame: int,
    settings: DrumSettings,
    fps: float,
) -> float:
    """Seconds until the masked band falls to ``decay_ratio`` of its peak."""
    np = _numpy()
    span = max(2, int(settings.tail_window_s * fps))
    energy = magnitude[mask, frame : frame + span].sum(axis=0)
    if energy.size < 2:
        return 0.0
    peak = float(energy.max())
    if peak <= 0.0:
        return 0.0
    below = np.nonzero(energy < settings.decay_ratio * peak)[0]
    return float(below[0] / fps) if below.size else settings.tail_window_s


def _drop_bleed(features: list[HitFeatures], settings: DrumSettings) -> list[HitFeatures]:
    """Remove onsets that are bleed from other stems rather than drum hits.

    The drums stem is never clean: demucs leaves guitar and vocal bleed in it,
    and those show up as weak onsets.  Anything quieter than
    ``min_peak_ratio`` of the stem's own p95 peak is dropped — a *relative*
    threshold, because the absolute level of the stem depends on the mix.
    """
    if not features:
        return []
    np = _numpy()
    peaks = np.array([item.peak for item in features], dtype=float)
    floor = float(np.percentile(peaks, 95)) * settings.min_peak_ratio
    return [item for item in features if item.peak >= floor]


def _merge_close_hits(hits: list[DrumHit], min_gap_s: float) -> list[DrumHit]:
    """Collapse hits closer than ``min_gap_s``, keeping the louder one.

    ``wait`` in the onset detector already prevents most double triggers, but a
    flammed hit or a bleeding cymbal still produces two onsets a few
    milliseconds apart, and two identical notes there sound like a machine gun.
    """
    if not hits:
        return []
    merged: list[DrumHit] = [hits[0]]
    for hit in hits[1:]:
        previous = merged[-1]
        if hit.start - previous.start < min_gap_s:
            if hit.peak > previous.peak:
                merged[-1] = hit
            continue
        merged.append(hit)
    return merged


def _load_audio(path: Path) -> tuple[Any, int]:
    """Decode ``path`` to mono float32 at its own sample rate."""
    librosa = _librosa()
    try:
        samples, sample_rate = librosa.load(str(path), sr=None, mono=True)
    except Exception as exc:  # noqa: BLE001 - soundfile/soxr raise many types
        raise TranscriptionError(
            f"не удалось прочитать стем {path.name}: {_first_line(exc)}",
            hint="стем должен быть wav; пересоберите его командой sunomidi_stemscribe stems",
        ) from exc
    return samples, int(sample_rate)


def _librosa() -> Any:
    """Import librosa or explain how to install it."""
    try:
        import librosa  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - librosa ships with the extra
        raise TranscriptionError(
            "librosa не установлен: транскрипция барабанов невозможна",
            hint="установите зависимости: pip install -e .[analysis]",
        ) from exc
    return librosa


def _numpy() -> Any:
    """Import numpy or explain how to install it."""
    try:
        import numpy  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - numpy ships with the extra
        raise TranscriptionError(
            "numpy не установлен: транскрипция барабанов невозможна",
            hint="установите зависимости: pip install -e .[analysis]",
        ) from exc
    return numpy


def _pretty_midi() -> Any:
    """Import pretty_midi or explain how to install it."""
    try:
        import pretty_midi  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - part of the transcription extra
        raise TranscriptionError(
            "pretty_midi не установлен: экспорт барабанов в MIDI невозможен",
            hint="установите зависимости: pip install -e .[transcription]",
        ) from exc
    return pretty_midi


def _first_line(exc: BaseException) -> str:
    """First line of an exception message, for compact user-facing errors."""
    text = str(exc).strip().splitlines()
    return text[0] if text else exc.__class__.__name__


def _emit(progress: ProgressCallback | None, message: str) -> None:
    """Call ``progress`` if any; keeps the call sites one-liners."""
    if progress is not None:
        progress(message)
