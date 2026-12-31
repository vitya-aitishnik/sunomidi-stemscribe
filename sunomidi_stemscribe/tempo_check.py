"""Сверка темпа: микс против перкуссии, выбор уровня при half/double-time."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

#: насколько темп по миксу и по перкуссии должен совпасть, чтобы считаться одним.
TEMPO_AGREEMENT = 0.02
#: разумный диапазон «настоящего» темпа: за его пределами чаще half/double-time.
PLAUSIBLE_BPM = (60.0, 190.0)


def _percussive_pass(
    samples: np.ndarray,
    sample_rate: int,
    device: str,
    out_root: Path,
    progress=None,
) -> tuple[float, list[float], list[float]]:
    """Прогнать трекер по перкуссионной составляющей микса.

    HPSS отделяет удары от гармонии без Demucs: на замере владельца это заняло
    29 с против 331 с у полного разделения, а темп дало тот же, что и настоящий
    стем барабанов (120.00 в обоих случаях). Тишина или отсутствие ударов —
    не ошибка: тогда возвращаем нули и анализ остаётся на миксе.
    """
    import librosa  # noqa: PLC0415 - тяжёлый импорт
    import soundfile as sf  # noqa: PLC0415

    from .rhythm import _bpm_from_beats, _clean_beats, _emit, _track_beats  # noqa: PLC0415 - цикл импортов

    if getattr(samples, "size", 0) == 0:
        return 0.0, [], []

    _emit(progress, "анализ: сверка темпа по перкуссии")
    try:
        percussive = librosa.effects.percussive(samples, margin=4.0)
    except Exception:  # noqa: BLE001 - HPSS не обязателен, микс уже посчитан
        return 0.0, [], []

    peak = float(np.max(np.abs(percussive))) if getattr(percussive, "size", 0) else 0.0
    if peak < 0.02:  # нет ударов: чистый пэд или вокал без ритма
        return 0.0, [], []

    with tempfile.TemporaryDirectory(prefix="sunomidi-perc-", dir=out_root if out_root.is_dir() else None) as tmp:
        wav = Path(tmp) / "percussion.wav"
        sf.write(wav, percussive, sample_rate)
        try:
            beats, downbeats = _track_beats(wav, device)
        except Exception:  # noqa: BLE001 - сверка не должна ронять анализ
            return 0.0, [], []

    perc_beats = _clean_beats(list(beats))
    perc_downbeats = _clean_beats(list(downbeats))
    if len(perc_beats) < 4:
        return 0.0, [], []
    return _bpm_from_beats(perc_beats), perc_beats, perc_downbeats


def _reconcile_tempo(mix_bpm: float, percussive_bpm: float) -> tuple[float, str, str]:
    """Решить, какому темпу верить, и объяснить решение одной строкой.

    Правила: совпали в пределах 2 % — берём перкуссионный (сетка чище);
    расходятся ровно в 1.5/2/3 раза — это half- или double-time, выбираем
    уровень внутри разумного диапазона; иначе верим перкуссии и помечаем темп
    как спорный, чтобы это было видно в ``meta.json``.
    """
    if percussive_bpm <= 0:
        return mix_bpm, "mix", ""
    if mix_bpm <= 0:
        return percussive_bpm, "percussion", "микс не дал темпа"

    low, high = sorted((mix_bpm, percussive_bpm))
    ratio = high / low

    if abs(mix_bpm - percussive_bpm) / percussive_bpm <= TEMPO_AGREEMENT:
        return percussive_bpm, "both", ""

    for level, name in ((2.0, "double-time"), (3.0, "triple-time"), (1.5, "3:2")):
        if abs(ratio - level) <= 0.06:
            floor, ceil = PLAUSIBLE_BPM
            in_range = [bpm for bpm in (mix_bpm, percussive_bpm) if floor <= bpm <= ceil]
            if len(in_range) == 1:
                chosen = in_range[0]
            else:
                # оба уровня правдоподобны: берём тот, что слышно по миксу, и честно
                # помечаем, что уровень спорный — решать владельцу, а не программе
                chosen = mix_bpm
            source = "percussion" if chosen == percussive_bpm else "mix"
            note = (
                f"микс и перкуссия расходятся в {ratio:.2f} раза ({name}): "
                f"взято {chosen:.2f} BPM, уровень спорный"
            )
            return chosen, source, note

    return percussive_bpm, "percussion", (
        f"темп по миксу {mix_bpm:.2f} и по перкуссии {percussive_bpm:.2f} не совпали: "
        "взят перкуссионный"
    )
