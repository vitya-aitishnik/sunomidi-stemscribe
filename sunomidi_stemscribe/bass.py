"""Бас по основному тону: pyin плюс разрез там, где слышна атака.

Почему не basic-pitch: он полифонический и на басовом стеме переоценивает
вдвое — 553 группы атак на 312 слышимых ударов (трек 3:14). Уборка потом душит
этот мусор вместе с настоящими ударами: в готовом MIDI остаётся 113 нот и 75 %
пропущенных атак. Монофоническому инструменту нужен монофонический метод.

Как: pyin даёт высоту в каждый кадр, ноты режутся по смене высоты и по паузам.
Одного этого мало — повторный удар по той же ноте высоту не меняет, и питч-трекер
его не видит (измерено: 37 % пропуска). Поэтому внутри звучащей ноты ставится
дополнительный разрез там, где детектор атак нашёл удар. Вместе: 15 % пропуска
на независимом детекторе против 75 % у прежнего пути.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .errors import TranscriptionError
from .transcription import NoteEvent, ProgressCallback
from .velocity import velocity_from_percentiles

#: Разница высот в полутонах, после которой начинается новая нота.
PITCH_STEP_SEMITONES = 0.7


def _librosa() -> Any:
    try:
        import librosa  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - librosa в зависимостях пайплайна
        raise TranscriptionError("librosa не установлена: бас не транскрибируется") from exc
    return librosa


def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf  # noqa: PLC0415

    try:
        data, rate = sf.read(str(path), always_2d=True)
    except Exception as exc:  # noqa: BLE001 - soundfile поднимает разные типы
        raise TranscriptionError(
            f"не читается {path.name}: бас не транскрибируется",
            hint="стем должен быть wav: пересоберите его командой sunomidi_stemscribe stems",
        ) from exc
    return np.asarray(data.mean(axis=1), dtype=np.float32), int(rate)


def segment_notes(
    times: np.ndarray,
    midi: np.ndarray,
    *,
    join_gap_s: float,
    min_len_s: float,
) -> list[tuple[float, float, float]]:
    """Нарезать поток высот на ноты: ``(начало, конец, средняя высота)``.

    Нота кончается на смене высоты больше :data:`PITCH_STEP_SEMITONES` или после
    паузы длиннее ``join_gap_s``. Уже ``min_len_s`` отбрасывается: это щелчки
    питч-трекера, а не игра.
    """
    notes: list[tuple[float, float, float]] = []
    start: float | None = None
    last_t: float | None = None
    pitch_sum = 0.0
    pitch_n = 0
    last_pitch: float | None = None

    for t, p in zip(times, midi):
        voiced = np.isfinite(p)
        if not voiced:
            if start is not None and last_t is not None and t - last_t > join_gap_s:
                notes.append((start, last_t, pitch_sum / max(pitch_n, 1)))
                start, pitch_n, pitch_sum = None, 0, 0.0
            continue
        if start is None:
            start, last_pitch = float(t), float(p)
            pitch_sum, pitch_n = float(p), 1
        elif last_pitch is not None and abs(p - last_pitch) > PITCH_STEP_SEMITONES:
            notes.append((start, float(t), pitch_sum / max(pitch_n, 1)))
            start, pitch_sum, pitch_n = float(t), float(p), 1
            last_pitch = float(p)
        else:
            pitch_sum += float(p)
            pitch_n += 1
            last_pitch = float(p)
        last_t = float(t)
    if start is not None and last_t is not None:
        notes.append((start, last_t, pitch_sum / max(pitch_n, 1)))
    return [note for note in notes if note[1] - note[0] >= min_len_s]


def split_at_onsets(
    notes: Sequence[tuple[float, float, float]],
    onsets: Sequence[float],
    margin_s: float,
) -> list[tuple[float, float, float]]:
    """Разрезать ноту в каждом ударе, который попал внутрь её звучания.

    ``margin_s`` не даёт разрезать край ноты: удар ближе запаса — это её же атака
    или хвост, и новый кусок вышел бы короче зазора между ударами.
    """
    out: list[tuple[float, float, float]] = []
    for start, end, pitch in notes:
        inner = [t for t in onsets if start + margin_s < t < end - margin_s]
        previous = start
        for when in inner:
            out.append((previous, when, pitch))
            previous = when
        out.append((previous, end, pitch))
    return out


def transcribe_bass_f0(
    path: Path,
    settings: Settings,
    *,
    stem_name: str = "bass",
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Ноты баса из потока основного тона с разрезами по аудио-атакам."""
    bass = settings.bass
    lib = _librosa()
    samples, rate = _load_mono(Path(path))
    if progress is not None:
        progress(f"бас: pyin по {Path(path).name}")

    f0, voiced, _ = lib.pyin(
        samples,
        fmin=bass.fmin_hz,
        fmax=bass.fmax_hz,
        sr=rate,
        hop_length=bass.hop_length,
        frame_length=bass.frame_length,
        fill_na=np.nan,
        center=True,
    )
    times = lib.times_like(f0, sr=rate, hop_length=bass.hop_length)
    with np.errstate(invalid="ignore"):
        midi = lib.hz_to_midi(f0)
    midi = np.where(np.isfinite(f0) & voiced, midi, np.nan)

    segments = segment_notes(times, midi, join_gap_s=bass.join_gap_s, min_len_s=bass.min_len_s)

    envelope = lib.onset.onset_strength(y=samples, sr=rate, hop_length=bass.onset_hop)
    frames = lib.onset.onset_detect(
        onset_envelope=envelope,
        sr=rate,
        hop_length=bass.onset_hop,
        delta=bass.onset_delta,
        wait=bass.onset_wait,
    )
    onsets = [float(t) for t in lib.frames_to_time(frames, sr=rate, hop_length=bass.onset_hop)]
    pieces = split_at_onsets(segments, onsets, margin_s=bass.split_margin_s)

    peaks = [
        float(np.abs(samples[int(start * rate):int(start * rate) + int(0.06 * rate)]).max())
        if int(start * rate) < len(samples) else 0.0
        for start, _end, _pitch in pieces
    ]
    velocities = velocity_from_percentiles(peaks, settings.velocity)

    notes: list[NoteEvent] = []
    for (start, end, pitch), peak, velocity in zip(pieces, peaks, velocities, strict=True):
        notes.append(
            NoteEvent(
                pitch=int(round(pitch)),
                start=float(start),
                end=float(max(end, start + 0.03)),
                velocity=int(velocity),
                confidence=1.0,
                stem=stem_name,
                amplitude=float(peak),
            )
        )
    notes.sort(key=lambda note: (round(note.start, 6), note.pitch))
    if progress is not None:
        progress(f"бас: {len(notes)} нот по основному тону, {len(onsets)} атак в аудио")
    return notes
