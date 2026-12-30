"""Кандидатный файл: тот же стем, низкий порог, ноты с поддержкой в аудио.

Зачем: у модели на обычном пороге (0.5/0.3) пропусков немного — на треке 3:14
это 5.6 % атак по стему ``other``, — но в готовый MIDI доезжает 46 %, потому что
правила склейки и удлинения забирают ритм. Проверено: ослабление правил
возвращает 6–12 атак из 45, то есть их устройство тут не лечится.

Низкий порог (0.3/0.2) даёт 1599 нот вместо 629 и пропуск 10.5 % вместо 22.7 %
на гитаре, а на ``other`` трека 3:14 — 1.8 % вместо 39.6 % в готовом файле.
Цена — мусор. Поэтому кандидаты фильтруются по поддержке в аудио: нота остаётся,
если рядом есть найденная атака **или** она длиннее ``support_min_len_s``.

Это второй файл рядом с обычным, а не замена: обычный играбельный, кандидатный
показывает, что модель слышала, и его владелец разбирает руками.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import TranscriptionError
from .transcription import NoteEvent, ProgressCallback

#: Суффикс файла кандидатов: ``other.candidates.mid`` рядом с ``other.mid``.
CANDIDATE_SUFFIX = ".candidates"

Predictor = Callable[[Path], Sequence[Sequence[Any]]]


def _librosa() -> Any:
    try:
        import librosa  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise TranscriptionError("librosa не установлена: кандидаты не построить") from exc
    return librosa


def _audio_onsets(path: Path) -> tuple[list[float], int]:
    import soundfile as sf  # noqa: PLC0415

    lib = _librosa()
    data, rate = sf.read(str(path), always_2d=True)
    mono = data.mean(axis=1)
    envelope = lib.onset.onset_strength(y=mono, sr=rate, hop_length=256)
    frames = lib.onset.onset_detect(onset_envelope=envelope, sr=rate, hop_length=256)
    return [float(t) for t in lib.frames_to_time(frames, sr=rate, hop_length=256)], int(rate)


def candidate_notes(
    path: Path,
    settings: Settings,
    *,
    stem_name: str = "",
    predictor: Predictor | None = None,
    progress: ProgressCallback | None = None,
) -> list[NoteEvent]:
    """Ноты низкого порога, оставленные только там, где аудио их поддерживает."""
    options = settings.candidates
    if progress is not None:
        progress(f"{stem_name or Path(path).stem}: кандидатный проход (порог "
                 f"{options.onset_threshold}/{options.frame_threshold})")

    if predictor is None:
        from .melodic import build_predictor  # noqa: PLC0415

        run = build_predictor(
            _low_threshold_settings(settings)
        )
    else:
        run = predictor

    try:
        raw = list(run(Path(path)))
    except TranscriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - basic-pitch и librosa поднимают разные типы
        raise TranscriptionError(
            f"кандидатный проход не смог прочитать {Path(path).name}: {exc}"
        ) from exc

    onsets, _rate = _audio_onsets(Path(path))
    kept: list[NoteEvent] = []
    for event in raw:
        start = float(event[0])
        end = float(event[1])
        pitch = int(event[2])
        amplitude = float(event[3]) if len(event) > 3 else 0.0
        supported = any(abs(t - start) <= options.support_tol_s for t in onsets)
        long_enough = (end - start) >= options.support_min_len_s
        if not (supported or long_enough):
            continue
        kept.append(
            NoteEvent(
                pitch=pitch,
                start=start,
                end=end,
                velocity=0,
                confidence=1.0,
                stem=stem_name,
                amplitude=amplitude,
                flags=() if supported else ("no_audio_support",),
            )
        )
    kept.sort(key=lambda note: (round(note.start, 6), note.pitch))
    if progress is not None:
        progress(f"{stem_name or Path(path).stem}: кандидатов {len(kept)} из {len(raw)}")
    return kept


def _low_threshold_settings(settings: Settings):
    """Копия настроек распознавания с порогами кандидатного прохода."""
    import dataclasses

    return dataclasses.replace(
        settings.melodic,
        onset_threshold=settings.candidates.onset_threshold,
        frame_threshold=settings.candidates.frame_threshold,
        # Порог минимальной длины не может быть меньше окна «одна и та же
        # атака»: иначе настройки противоречат друг другу и падают на проверке.
        min_note_s=max(
            settings.candidates.min_note_ms / 1000.0,
            settings.melodic.same_onset_s + 0.005,
        ),
    )
