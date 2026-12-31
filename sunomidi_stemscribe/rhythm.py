"""Stage 2 — tempo, beat grid, downbeats and key (M2).

Rhythm and tonality are estimated on the *full mix*, before separation:
drums and bass give the most reliable grid and a solo stem tends to smear it.
The result feeds the MIDI export (grid, time signature) and ``meta.json``.

Two models do the work:

* **beat_this** ``final0`` with ``dbn=False`` — beats and downbeats in seconds.
  The DBN post-processing is deliberately off: it drags in madmom, whose model
  weights are CC BY-NC-SA, so it has no place in this project.
* **librosa** ``chroma_cens`` plus the Krumhansl–Kessler key profiles, which we
  correlate ourselves over the 12 transpositions — librosa ships a chroma
  extractor but no key detector, and madmom's is NC-licensed.

Tempo is reported twice.  ``bpm`` is the median inter-beat interval: it is the
number a musician recognises and the one a single skipped beat cannot move.
``bpm_mean`` is ``(last beat - first beat) / (beats - 1)``: the median of a grid
quantised to milliseconds lands on a neighbouring value (88.24 against 89.07 on
the reference song), and a grid built from it falls behind the real beats by
1.5 s at the end of a three-minute track.  The mean is the tempo a DAW needs
for a constant-tempo edit; the export still prefers its per-bar tempo map.

The metre is the median number of beats between downbeats, and the key
confidence is the Pearson correlation of the best profile (0..1).

Nothing heavy is imported at module level: ``librosa`` and ``beat_this`` are
imported inside the functions that call them, so ``sunomidi_stemscribe --help`` and the
CLI stay usable on a bare interpreter.
"""

from __future__ import annotations

import json
import statistics
import time
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .config import APP_NAME, APP_VERSION, SUPPORTED_EXTENSIONS, Settings
from .errors import AnalysisError, UsageError
from .separation import file_sha256, resolve_device
from .tempo_check import _percussive_pass, _reconcile_tempo

ProgressCallback = Callable[[str], None]

#: beat_this checkpoint. ``final0`` is trained on everything except GTZAN seed 0.
RHYTHM_CHECKPOINT: Final[str] = "final0"

#: короче 0.12 с (500 BPM) долей не бывает: это дребезг трекера, а не ритм.
MIN_BEAT_INTERVAL: Final[float] = 0.12
#: длиннее 2 с (30 BPM) — пропуск доли или фермата, для темпа не годится.
MAX_BEAT_INTERVAL: Final[float] = 2.0
#: интервалы в пределах 4 % считаем одной и той же долей.
CLUSTER_TOLERANCE: Final[float] = 0.04

#: насколько темп по миксу и по перкуссии должен совпасть, чтобы считаться одним.
TEMPO_AGREEMENT: Final[float] = 0.02
#: разумный диапазон «настоящего» темпа: за его пределами чаще half/double-time.
PLAUSIBLE_BPM: Final[tuple[float, float]] = (60.0, 190.0)
#: жёсткость маски HPSS: больше — чище перкуссия, но тише мелодика.
PERCUSSION_MARGIN: Final[float] = 4.0

#: file name the checkpoint has inside the Windows build (81 МБ, качается при сборке).
RHYTHM_CHECKPOINT_FILE: Final[str] = "beat_this-final0.ckpt"


def rhythm_checkpoint_path() -> str:
    """Return the checkpoint to hand to beat_this.

    In the Windows build the weights lie next to the exe: без них beat_this
    лезет на сервер JKU, и в офлайне (или если сервер недоступен) запуск
    падает с «Could not load the checkpoint». Из исходников имени хватает —
    beat_this сам скачает файл в свой кэш.
    """
    from .runtime import bundled_file

    found = bundled_file(RHYTHM_CHECKPOINT_FILE)
    return str(found) if found is not None else RHYTHM_CHECKPOINT

#: Sample rate for chroma: 22050 is librosa's default and halves decode time.
KEY_SAMPLE_RATE: Final[int] = 22_050

#: Chroma frame size; 2048 is enough for a key estimate and much faster than 512.
KEY_HOP_LENGTH: Final[int] = 2048

#: Key detector this stage drives (see docs/model-notes.md section 7).
KEY_DETECTOR: Final[str] = "krumhansl"

#: Pitch classes in chroma order (index 0 is C).
KEY_NAMES: Final[tuple[str, ...]] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)

#: Krumhansl–Kessler probe-tone profiles, starting on the tonic.
KRUMHANSL_MAJOR: Final[tuple[float, ...]] = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
)
KRUMHANSL_MINOR: Final[tuple[float, ...]] = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
)

#: Metres this stage reports: 3/4, 4/4 and 6/8. Anything else falls back to 4/4.
METER_CANDIDATES: Final[tuple[int, ...]] = (3, 4, 6)

#: Meter used when the downbeat pattern does not resolve to a candidate.
DEFAULT_METER: Final[int] = 4

#: Note value of the denominator: compound metres are written over 8.
TIME_SIGNATURE_DENOMINATORS: Final[dict[int, int]] = {6: 8}

DEFAULT_KEY_ROOT: Final[str] = "C"
DEFAULT_KEY_MODE: Final[str] = "major"

#: Fraction by which an unresolved meter loses confidence.
METER_FALLBACK_PENALTY: Final[float] = 0.5

#: Plausible number of beats between two downbeats; 0 and absurd gaps are noise.
MIN_BEATS_PER_BAR: Final[int] = 1
MAX_BEATS_PER_BAR: Final[int] = 12


@dataclass(slots=True, frozen=True)
class KeyEstimate:
    """Tonic and mode, with a confidence in ``0..1``."""

    tonic: str = DEFAULT_KEY_ROOT
    mode: str = DEFAULT_KEY_MODE
    confidence: float = 0.0

    def label(self) -> str:
        """Human readable label such as ``"F# minor"``."""
        return f"{self.tonic} {self.mode}"


@dataclass(slots=True)
class RhythmResult:
    """What the analysis stage measured on the mix.

    ``bpm`` is the median inter-beat tempo, ``bpm_mean`` the mean one (see the
    module docstring: the two disagree by a few hundredths of a BPM, which is
    enough to lose a second and a half over a three-minute song), ``meter`` the
    number of beats in a bar (3, 4 or 6 for real music), ``downbeats`` a subset
    of ``beats``.  ``key_confidence`` is the Pearson correlation of the winning
    Krumhansl profile with the chroma, clamped to ``0..1``;
    ``meter_confidence`` is the share of downbeat intervals that agree with
    ``meter``.
    """

    bpm: float = 0.0
    meter: int = DEFAULT_METER
    downbeats: list[float] = field(default_factory=list)
    beats: list[float] = field(default_factory=list)
    key_root: str = DEFAULT_KEY_ROOT
    key_mode: str = DEFAULT_KEY_MODE
    key_confidence: float = 0.0
    duration: float = 0.0
    meter_confidence: float = 0.0
    #: mean inter-beat tempo, full precision; ``0.0`` when it cannot be measured
    bpm_mean: float = 0.0
    #: tempo measured on the percussive layer; ``0.0`` when the check did not run
    bpm_percussive: float = 0.0
    #: which measurement the reported ``bpm`` came from: ``mix``/``both``/``percussion``
    tempo_source: str = "mix"
    #: human-readable note when the two measurements disagreed
    tempo_note: str = ""

    @property
    def beat_period(self) -> float:
        """Seconds per beat, derived from ``bpm`` (``0.0`` when unknown)."""
        return 60.0 / self.bpm if self.bpm > 0 else 0.0

    @property
    def beat_period_mean(self) -> float:
        """Seconds per beat, derived from ``bpm_mean`` (``0.0`` when unknown)."""
        return 60.0 / self.bpm_mean if self.bpm_mean > 0 else 0.0

    @property
    def time_signature(self) -> tuple[int, int]:
        """Metre as ``(numerator, denominator)``; compound metres are over 8."""
        return (self.meter, TIME_SIGNATURE_DENOMINATORS.get(self.meter, 4))

    @property
    def key_label(self) -> str:
        """Key as ``"C major"``."""
        return f"{self.key_root} {self.key_mode}"


@dataclass(slots=True)
class AnalysisResult:
    """Tempo, grid and tonality of one song, in the shape the pipeline expects."""

    bpm: float = 0.0
    #: beat positions in seconds, ascending.
    beats: tuple[float, ...] = ()
    #: downbeat positions in seconds, a subset of ``beats``.
    downbeats: tuple[float, ...] = ()
    time_signature: tuple[int, int] = (4, 4)
    key: KeyEstimate = field(default_factory=KeyEstimate)
    #: key changes found inside the song, as ``(time_s, key)`` pairs.
    modulations: tuple[tuple[float, KeyEstimate], ...] = ()
    duration: float = 0.0
    #: ``meta.json`` written by the analysis stage, if any.
    meta_path: Path | None = None
    #: mean inter-beat tempo (``bpm`` keeps the median); ``0.0`` when unknown.
    bpm_mean: float = 0.0
    #: tempo measured on the percussive layer; ``0.0`` when the check did not run
    bpm_percussive: float = 0.0
    #: which measurement the reported ``bpm`` came from: ``mix``/``both``/``percussion``
    tempo_source: str = "mix"
    #: human-readable note when the two measurements disagreed
    tempo_note: str = ""

    @property
    def beat_period(self) -> float:
        """Seconds per beat, derived from ``bpm`` (``0.0`` when unknown)."""
        return 60.0 / self.bpm if self.bpm > 0 else 0.0

    @property
    def beat_period_mean(self) -> float:
        """Seconds per beat, derived from ``bpm_mean`` (``0.0`` when unknown)."""
        return 60.0 / self.bpm_mean if self.bpm_mean > 0 else 0.0

    @classmethod
    def from_rhythm(cls, result: RhythmResult, *, meta_path: Path | None = None) -> AnalysisResult:
        """Convert a :class:`RhythmResult` into the pipeline-facing shape."""
        return cls(
            bpm=result.bpm,
            beats=tuple(result.beats),
            downbeats=tuple(result.downbeats),
            time_signature=result.time_signature,
            key=KeyEstimate(
                tonic=result.key_root,
                mode=result.key_mode,
                confidence=result.key_confidence,
            ),
            modulations=(),
            duration=result.duration,
            meta_path=meta_path,
            bpm_mean=result.bpm_mean,
            bpm_percussive=result.bpm_percussive,
            tempo_source=result.tempo_source,
            tempo_note=result.tempo_note,
        )


# --- public API ---------------------------------------------------------------


def analyze(
    path: Path | str,
    device: str = "auto",
    progress: ProgressCallback | None = None,
    *,
    out_dir: Path | str | None = None,
) -> RhythmResult:
    """Measure tempo, beat grid, downbeats, metre and key of ``path``.

    Parameters
    ----------
    path:
        ``.mp3`` or ``.wav`` mix to analyse.
    device:
        ``auto`` picks CUDA when available, otherwise CPU; ``beat_this`` has no
        MPS path, so ``mps`` is downgraded to CPU instead of failing mid-run.
    progress:
        Optional ``callback(message)`` with Russian stage messages.
    out_dir:
        Output root for ``meta.json``; the file lands in
        ``<out_dir>/<song-slug>/meta.json``.  Defaults to ``./out``, the same
        root :class:`~sunomidi_stemscribe.config.Settings` uses.

    Returns
    -------
    RhythmResult
        Tempo (median inter-beat, 2 decimals), metre, beats, downbeats, tonic,
        mode, key confidence and the decoded duration.

    Raises
    ------
    UsageError
        The file is missing, is not a file, has the wrong extension or is empty.
    AnalysisError
        ``beat_this`` found no usable grid, or the audio cannot be decoded.

    Notes
    -----
    ``meta.json`` is rewritten on every call: it records the sha256 of the
    input, so a later ``sunomidi_stemscribe run`` can tell whether the analysis still
    belongs to the file on disk.  The payload is built by
    :func:`analysis_payload`, which the M6 export reuses and extends.
    """
    started = time.perf_counter()
    song = _input_path(path)
    settings = Settings(out_dir=Path(out_dir).expanduser()) if out_dir is not None else Settings()

    digest = file_sha256(song)
    _emit(progress, f"анализ: {song.name}, sha256 {digest[:12]}")
    resolved = _resolve_device(device, progress)

    _emit(progress, f"анализ: чтение аудио ({KEY_SAMPLE_RATE} Гц, моно)")
    samples, sample_rate = _load_mono(song)
    duration = float(len(samples) / sample_rate) if sample_rate else 0.0

    _emit(
        progress,
        f"анализ: доли и сильные доли (beat_this {RHYTHM_CHECKPOINT}, dbn=False, "
        f"устройство {resolved})",
    )
    beats, downbeats = _track_beats(song, resolved)
    beats = _clean_beats(beats)
    downbeats = _clean_beats(downbeats)
    bpm = _bpm_from_beats(beats)
    bpm_mean = _bpm_mean_from_beats(beats)

    # Второй голос: тот же трекер по перкуссионной составляющей. В миксе долю
    # размывают бас, гитара и вокал, и трекер вставляет phantom-доли; на
    # перкуссии их нет — на заготовке владельца это дало 120.00 вместо 136.36.
    bpm_percussive, perc_beats, perc_downbeats = _percussive_pass(
        samples, sample_rate, resolved, Path(out_dir or Settings().out_dir), progress
    )
    if perc_beats:
        bpm, tempo_source, tempo_note = _reconcile_tempo(bpm, bpm_percussive)
        if tempo_source != "mix":
            beats, downbeats = perc_beats, perc_downbeats
            bpm_mean = _bpm_mean_from_beats(beats)
    else:
        tempo_source, tempo_note = "mix", ""

    meter, meter_confidence = _estimate_meter(beats, downbeats)

    _emit(progress, "анализ: тональность (chroma_cens + профили Крумхансля)")
    key_root, key_mode, key_confidence = _key_from_chroma(_chroma_mean(samples, sample_rate))

    result = RhythmResult(
        bpm=bpm,
        meter=meter,
        downbeats=downbeats,
        beats=beats,
        key_root=key_root,
        key_mode=key_mode,
        key_confidence=key_confidence,
        duration=duration,
        meter_confidence=meter_confidence,
        bpm_mean=bpm_mean,
        bpm_percussive=bpm_percussive,
        tempo_source=tempo_source,
        tempo_note=tempo_note,
    )

    meta_path = settings.meta_path(song)
    payload = analysis_payload(
        result,
        song=song,
        sha256=digest,
        size=song.stat().st_size,
        device=resolved,
        elapsed_s=time.perf_counter() - started,
    )
    from .hashes import canonical_decode_hash  # noqa: PLC0415 - диагностика

    payload["hashes"] = {"canonical_decode": canonical_decode_hash(song, settings)}
    _write_json(meta_path, payload)
    _emit(progress, f"анализ: meta.json → {meta_path}")
    return result


def estimate_rhythm(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> AnalysisResult:
    """Run :func:`analyze` with :class:`Settings` and adapt the result.

    This is the entry point the pipeline calls: it keeps the analysis knobs in
    one place (output root, device) and returns the tuple-based
    :class:`AnalysisResult` that export and the CLI already consume.
    """
    result = analyze(song, settings.device, progress=progress, out_dir=settings.out_dir)
    return AnalysisResult.from_rhythm(result, meta_path=settings.meta_path(Path(song)))


def estimate_key(
    song: Path,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[KeyEstimate, tuple[tuple[float, KeyEstimate], ...]]:
    """Estimate just the global key, without the beat grid.

    Cheaper than :func:`analyze` when only the tonality is needed (the GUI key
    badge, M7).  Modulations are not segmented yet: they are a 8–16 s sliding
    window over the same chroma, planned together with chord analysis.
    """
    path = _input_path(song)
    _emit(progress, "тональность: чтение аудио")
    samples, sample_rate = _load_mono(path)
    root, mode, confidence = _key_from_chroma(_chroma_mean(samples, sample_rate))
    return KeyEstimate(tonic=root, mode=mode, confidence=confidence), ()


# --- meta.json ----------------------------------------------------------------


#: Тонику можно задать руками: ``G#m``, ``Bb minor``, ``C``.  Машина слышит лад
#: хуже владельца, а фильтр по ладу бьёт по нотам, поэтому ручной ответ главнее.
_KEY_TEXT: Final[re.Pattern[str]] = re.compile(
    r"^\s*([A-Ga-g])([#b♯♭]?)\s*(m|min|minor|maj|major|dur|м|минор|мажор)?\s*$"
)
_KEY_LETTERS: Final[dict[str, int]] = {
    "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
}


def parse_key(text: str) -> KeyEstimate:
    """``G#m`` / ``Bb minor`` / ``C`` → :class:`KeyEstimate` без догадок.

    Ошибка в букве или знаке — :class:`ValueError` с подсказкой: молча
    подставить тональность по умолчанию здесь нельзя, от неё зависит, какие
    ноты будут удалены.
    """
    match = _KEY_TEXT.match(str(text))
    if match is None:
        raise ValueError(
            f"не понять тональность {text!r}; ожидается вид G#m, Bb minor или C"
        )
    letter, accidental, suffix = match.groups()
    semitone = _KEY_LETTERS[letter.upper()]
    if accidental in ("#", "♯"):
        semitone += 1
    elif accidental in ("b", "♭"):
        semitone -= 1
    semitone %= 12
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    mode = "minor" if (suffix or "").lower().rstrip(".") in {"m", "min", "minor", "м", "минор"} else "major"
    return KeyEstimate(tonic=names[semitone], mode=mode, confidence=1.0)


def estimate_key_from_stems(
    paths: Sequence[Path],
    *,
    progress: ProgressCallback | None = None,
) -> KeyEstimate:
    """Тональность по гармоническим стемам, а не по всему миксу.

    Вокал и барабаны в хрома-усреднении только мешают: голос тянет тонику на
    себя, а бочка и хэт дают широкий шум.  Поэтому лад считается по сумме
    баса, ``other``, гитары и пианино — тех стемов, где вообще есть высота.
    """
    import numpy as np  # noqa: PLC0415

    chromas = []
    for path in paths:
        try:
            samples, sample_rate = _load_mono(Path(path))
        except Exception:  # noqa: BLE001 - битый стем не должен ломать оценку
            continue
        _emit(progress, f"тональность: хрома {Path(path).name}")
        chromas.append(_chroma_mean(samples, sample_rate))
    if not chromas:
        raise ValueError("нет ни одного пригодного стема для оценки тональности")
    mean = np.mean(np.vstack(chromas), axis=0)
    root, mode, confidence = _key_from_chroma(mean)
    return KeyEstimate(tonic=root, mode=mode, confidence=confidence)


def rewrite_meta_key(meta_path: Path, key: KeyEstimate) -> bool:
    """Обновить блок ``key`` в уже записанном ``meta.json``.

    Анализ пишет сайдкар по миксу, а тональность потом уточняется по
    гармоническим стемам. Без этой функции в ``meta.json`` оставался ключ по
    миксу (D major), а фильтр лада работал по стемному (D minor) — владелец
    видел в файле одну тональность, а получал ноты, отфильтрованные другой.
    """
    try:
        payload = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict) or "key" not in payload:
        return False
    payload["key"] = {
        "tonic": key.tonic,
        "mode": key.mode,
        "label": key.label(),
        "confidence": round(key.confidence, 4),
    }
    payload.setdefault("analysis", {})["key_source"] = "stems"
    Path(meta_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def analysis_payload(
    result: RhythmResult,
    *,
    song: Path,
    sha256: str,
    size: int,
    device: str,
    elapsed_s: float,
) -> dict[str, Any]:
    """Build the ``meta.json`` dictionary for one analysed song.

    Pure, so the GUI can preview it and tests can compare it.  M6 extends the
    same payload with the note lists instead of writing its own schema.
    """
    numerator, denominator = result.time_signature
    return {
        "app": {"name": APP_NAME, "version": APP_VERSION},
        "source": {
            "file": Path(song).name,
            "sha256": sha256,
            "bytes": int(size),
            "duration": round(result.duration, 3),
        },
        "tempo": {
            "bpm": result.bpm,
            "bpm_mean": round(result.bpm_mean, 3),
            "bpm_percussive": round(result.bpm_percussive, 2),
            "tempo_source": result.tempo_source,
            "tempo_note": result.tempo_note,
            "meter": result.meter,
            "time_signature": [numerator, denominator],
            "beat_period": round(result.beat_period, 4),
            "beat_period_mean": round(result.beat_period_mean, 6),
            "meter_confidence": round(result.meter_confidence, 4),
            "beats": [round(time_s, 4) for time_s in result.beats],
            "downbeats": [round(time_s, 4) for time_s in result.downbeats],
        },
        "key": {
            "tonic": result.key_root,
            "mode": result.key_mode,
            "label": result.key_label,
            "confidence": round(result.key_confidence, 4),
        },
        "analysis": {
            "milestone": "M2",
            "tracker": "beat_this",
            "checkpoint": RHYTHM_CHECKPOINT,
            "dbn": False,
            "key_detector": KEY_DETECTOR,
            "sample_rate": KEY_SAMPLE_RATE,
            "device": device,
            "elapsed_s": round(elapsed_s, 2),
        },
    }


# --- internals: input, audio --------------------------------------------------


def _input_path(path: Path | str) -> Path:
    """Validate ``path`` as a supported mix file and return it."""
    song = Path(path).expanduser()
    if not song.exists():
        raise UsageError(f"файл не найден: {song}")
    if not song.is_file():
        raise UsageError(f"это не файл: {song}")
    if song.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UsageError(
            f"формат {song.suffix or '(без расширения)'} не поддерживается, нужно: {supported}"
        )
    if song.stat().st_size == 0:
        raise UsageError(f"файл пуст: {song}")
    return song


def _resolve_device(device: str, progress: ProgressCallback | None = None) -> str:
    """Pick a real device and keep beat_this off MPS, which it cannot use."""
    resolved = resolve_device(device)
    if resolved == "mps":
        _emit(progress, "анализ: beat_this не поддерживает MPS, считаем на CPU")
        return "cpu"
    return resolved


def _load_mono(song: Path) -> tuple[Any, int]:
    """Decode ``song`` to mono float32 at :data:`KEY_SAMPLE_RATE`.

    Returns ``(samples, sample_rate)``; the sample array is a numpy vector.  A
    broken or unsupported codec is reported as an :class:`AnalysisError` with a
    hint, because that is the only thing the user can act on.
    """
    try:
        import librosa  # noqa: PLC0415 - heavy import, kept out of module scope
    except ImportError as exc:  # pragma: no cover - librosa ships with the extra
        raise AnalysisError(
            "librosa не установлен: анализ тональности невозможен",
            hint="установите зависимости: pip install -e .[analysis]",
        ) from exc
    try:
        samples, sample_rate = librosa.load(str(song), sr=KEY_SAMPLE_RATE, mono=True)
    except Exception as exc:  # noqa: BLE001 - soundfile/soxr raise many types
        raise AnalysisError(
            f"не удалось прочитать аудио {song.name} ({_first_line(exc)})",
            hint="поддерживаются .mp3 и .wav; битый файл нужно перекодировать, "
                 "для mp3 проверьте, что libsndfile или ffmpeg доступны",
        ) from exc
    return samples, int(sample_rate)


def _chroma_mean(samples: Any, sample_rate: int) -> Any:
    """Mean CENS chroma of the whole track, shape ``(12,)``."""
    import librosa  # noqa: PLC0415 - heavy import, kept out of module scope
    import numpy as np  # noqa: PLC0415 - heavy import, kept out of module scope

    chroma = librosa.feature.chroma_cens(
        y=samples, sr=sample_rate, hop_length=KEY_HOP_LENGTH
    )
    return np.asarray(chroma.mean(axis=1), dtype=float)


# --- internals: beats and metre -----------------------------------------------


def _file2beats_class() -> Any:
    """Return ``beat_this.inference.File2Beats`` or explain what to install."""
    try:
        from beat_this.inference import File2Beats  # noqa: PLC0415 - heavy import
    except ImportError as exc:
        raise AnalysisError(
            "beat_this не установлен: темп и сетку долей определить нечем",
            hint="установите зависимости: pip install beat-this",
        ) from exc
    return File2Beats


def _track_beats(song: Path, device: str) -> tuple[list[float], list[float]]:
    """Run beat_this on ``song`` and return ``(beats, downbeats)`` in seconds.

    ``dbn=False`` is not a tuning knob here: ``dbn=True`` pulls in madmom and
    its CC BY-NC-SA weights, which this project does not ship.
    """
    tracker = _file2beats_class()(
        checkpoint_path=rhythm_checkpoint_path(), device=device, dbn=False
    )
    try:
        first, second = tracker(str(song))
    except AnalysisError:
        raise
    except Exception as exc:  # noqa: BLE001 - beat_this raises bare Exception too
        raise AnalysisError(
            f"beat_this не смог разобрать {song.name}: {_first_line(exc)}"
        ) from exc
    beats, downbeats = _beats_first(first, second)
    return _sorted_floats(beats), _sorted_floats(downbeats)


def _beats_first(first: Any, second: Any) -> tuple[Any, Any]:
    """Order the two prediction arrays as ``(beats, downbeats)``.

    beat_this returns ``(beats, downbeats)``, but its own ``File2File`` wrapper
    unpacks them the other way round, so the naming is not to be trusted.  The
    beat array is always the denser one — there is one downbeat per bar.
    """
    if len(second) > len(first):
        return second, first
    return first, second


def _sorted_floats(values: Any) -> list[float]:
    """Convert a numpy array of seconds into an ascending list of floats."""
    if values is None:
        return []
    return sorted(float(value) for value in values)


def _bpm_from_beats(beats: list[float]) -> float:
    """Tempo of the dominant inter-beat period, rounded to 0.01 BPM.

    Медиана всех интервалов подводит, когда трекер вставил лишние доли: на
    заготовке владельца (DAW 120 BPM) половина интервалов была 0.50 с, но
    рядом стояли 0.42 с и дубли по 0.08 с — и медиана уехала на 0.44 с,
    то есть 136 BPM вместо 120. Поэтому период берётся не из всей выборки,
    а из самой населённой группы интервалов (см. :func:`_dominant_period`).
    """
    if len(beats) < 2:
        raise AnalysisError(
            "beat_this нашёл меньше двух долей: темп определить нельзя",
            hint="проверьте, что в записи есть ритмическая основа (барабаны, бас, щипки)",
        )
    intervals = [later - earlier for earlier, later in zip(beats, beats[1:]) if later > earlier]
    if not intervals:
        raise AnalysisError(
            "доли идут не по возрастанию: темп определить нельзя",
            hint="попробуйте перекодировать файл — возможно, он повреждён",
        )
    return round(60.0 / _dominant_period(intervals), 2)


def _clean_beats(beats: list[float]) -> list[float]:
    """Drop beats placed closer than a real beat can be.

    beat_this иногда ставит две доли почти вплотную (на заготовке владельца —
    80 мс). Для 500 BPM и выше это уже не музыка, а дребезг: такая пара тянет
    вниз и медиану, и средний темп, и ломает сетку при квантизации.
    """
    cleaned: list[float] = []
    for beat in beats:
        if not cleaned or beat - cleaned[-1] >= MIN_BEAT_INTERVAL:
            cleaned.append(beat)
    return cleaned


def _dominant_period(intervals: list[float]) -> float:
    """Return the period of the most populated cluster of intervals.

    Невозможные интервалы отбрасываются, затем ищется группа, в которую
    попадает больше всего интервалов (±4 %), и внутри неё берётся медиана.
    При равном размере выигрывает более длинный период: 120 BPM полезнее,
    чем 240, если трекер колебался между уровнями.
    """
    sane = [value for value in intervals if MIN_BEAT_INTERVAL <= value <= MAX_BEAT_INTERVAL]
    if not sane:
        return statistics.median(intervals)

    best: list[float] = []
    for centre in sane:
        low, high = centre * (1 - CLUSTER_TOLERANCE), centre * (1 + CLUSTER_TOLERANCE)
        cluster = [value for value in sane if low <= value <= high]
        if len(cluster) > len(best):
            best = cluster
        elif len(cluster) == len(best) and cluster and statistics.median(cluster) > statistics.median(best):
            best = cluster
    return statistics.median(best) if best else statistics.median(sane)


def _bpm_mean_from_beats(beats: list[float]) -> float:
    """Mean inter-beat tempo: ``60 / ((last - first) / (beats - 1))``.

    The median above is robust against a single missed beat but is biased when
    the tracker's grid is quantised: on the reference song its intervals are
    0.66/0.68 s and the median lands on 0.68 (88.24 BPM) while the song really
    runs at 89.07.  The mean spans the whole grid instead of picking one
    interval, so it carries no such bias — that is why the DAW export builds
    its tempo map on it.  Reported at full precision on purpose: rounding to
    0.01 BPM already costs milliseconds per minute.
    """
    if len(beats) < 2:
        return 0.0
    span = beats[-1] - beats[0]
    if span <= 0.0:
        return 0.0
    return 60.0 * (len(beats) - 1) / span


def _estimate_meter(beats: list[float], downbeats: list[float]) -> tuple[int, float]:
    """Metre from the median number of beats between downbeats, plus confidence.

    Confidence is the share of downbeat intervals that agree with the chosen
    metre.  When the median interval is not one of :data:`METER_CANDIDATES`
    (say 5 or 8, which means the tracker drifted or merged bars), 4/4 is
    reported and the confidence is halved, because 4/4 is the safe default for
    export and the number is flagged as doubtful instead of silently trusted.
    """
    per_bar = _beats_per_bar(beats, downbeats)
    if not per_bar:
        return DEFAULT_METER, 0.0
    candidate = int(round(statistics.median(per_bar)))
    share = per_bar.count(candidate) / len(per_bar)
    if candidate in METER_CANDIDATES:
        return candidate, round(share, 4)
    fallback_share = per_bar.count(DEFAULT_METER) / len(per_bar)
    return DEFAULT_METER, round(fallback_share * METER_FALLBACK_PENALTY, 4)


def _beats_per_bar(beats: list[float], downbeats: list[float]) -> list[int]:
    """Index distance between consecutive downbeats, in beats.

    Downbeats of beat_this are close to beat positions but not identical, so
    every downbeat is snapped to the first beat at or after it; intervals of 0
    (two downbeats inside one beat) and absurd gaps are dropped as noise.
    """
    if len(beats) < 2 or len(downbeats) < 2:
        return []
    import numpy as np  # noqa: PLC0415 - heavy import, kept out of module scope

    beat_grid = np.asarray(beats, dtype=float)
    indices = np.searchsorted(beat_grid, np.asarray(downbeats, dtype=float))
    indices = np.clip(indices, 0, len(beat_grid) - 1)
    gaps = np.diff(indices)
    return [
        int(gap)
        for gap in gaps
        if MIN_BEATS_PER_BAR <= int(gap) <= MAX_BEATS_PER_BAR
    ]


# --- internals: key -----------------------------------------------------------


def _key_from_chroma(chroma: Any) -> tuple[str, str, float]:
    """Best Krumhansl–Kessler match over 24 keys.

    Returns ``(tonic, mode, confidence)`` where confidence is the Pearson
    correlation of the winning profile with the chroma, clamped to ``0..1``.
    """
    import numpy as np  # noqa: PLC0415 - heavy import, kept out of module scope

    values = np.asarray(chroma, dtype=float).ravel()
    if values.size != len(KEY_NAMES) or not np.all(np.isfinite(values)):
        return DEFAULT_KEY_ROOT, DEFAULT_KEY_MODE, 0.0
    if float(values.std()) == 0.0:
        # Silent or percussive-only audio: no tonality to report.
        return DEFAULT_KEY_ROOT, DEFAULT_KEY_MODE, 0.0

    best_correlation = -2.0
    best_tonic = 0
    best_mode = DEFAULT_KEY_MODE
    for tonic in range(len(KEY_NAMES)):
        for mode, profile in (("major", KRUMHANSL_MAJOR), ("minor", KRUMHANSL_MINOR)):
            rotated = np.roll(np.asarray(profile, dtype=float), tonic)
            correlation = _pearson(values, rotated)
            if correlation > best_correlation:
                best_correlation = correlation
                best_tonic = tonic
                best_mode = mode
    confidence = round(min(1.0, max(0.0, best_correlation)), 4)
    return KEY_NAMES[best_tonic], best_mode, confidence


def _pearson(left: Any, right: Any) -> float:
    """Pearson correlation of two equal-length vectors (``0.0`` if flat)."""
    import numpy as np  # noqa: PLC0415 - heavy import, kept out of module scope

    left_centred = left - left.mean()
    right_centred = right - right.mean()
    denominator = float(np.sqrt((left_centred**2).sum() * (right_centred**2).sum()))
    if denominator == 0.0:
        return 0.0
    return float((left_centred * right_centred).sum() / denominator)


# --- internals: io and helpers ------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write ``payload`` atomically so a crash cannot leave a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _emit(progress: ProgressCallback | None, message: str) -> str:
    """Call ``progress`` if any and return ``message`` (keeps call sites short)."""
    if progress is not None:
        progress(message)
    return message


def _first_line(exc: BaseException) -> str:
    """First line of an exception message, truncated for the CLI."""
    text = str(exc).strip().splitlines()
    return text[0][:300] if text else type(exc).__name__
