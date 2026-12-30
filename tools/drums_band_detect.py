"""Детектор по полосам с адаптивным порогом, проверка на размеченном такте.

Владелец: 0:55 — кик, снейр, кик-кик, снейр, хэт восьмыми.
Цель: получить в этом такте кики в низкой полосе, снейры в 150–600 Гц,
хэты каждые 0.4 с, и чтобы лишнего не было.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
HOP = 256
WINDOW = (54.0, 60.0)

BANDS = {
    "kick": (40.0, 110.0),
    "snare": (150.0, 600.0),
    "hat": (6000.0, 16000.0),
}


def bandpass(mono, sr, lo, hi):
    nyq = sr / 2.0
    sos = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
    return sosfiltfilt(sos, mono)


def peaks(env, times, *, k_mad=6.0, refractory=0.12):
    median = float(np.median(env))
    mad = float(np.median(np.abs(env - median))) + 1e-12
    threshold = median + k_mad * mad
    found = []
    for index in range(1, len(env) - 1):
        if env[index] < threshold:
            continue
        if env[index] < env[index - 1] or env[index] < env[index + 1]:
            continue
        if found and times[index] - found[-1] < refractory:
            continue
        found.append(float(times[index]))
    return found, threshold


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    out = {}
    for name, (lo, hi) in BANDS.items():
        filtered = bandpass(mono, sr, lo, hi)
        env = np.abs(librosa.stft(filtered, n_fft=1024, hop_length=HOP)).sum(axis=0)
        times = librosa.frames_to_time(np.arange(env.size), sr=sr, hop_length=HOP)
        found, threshold = peaks(env, times)
        in_window = [round(t, 2) for t in found if WINDOW[0] <= t <= WINDOW[1]]
        out[name] = {"total": len(found), "in_window": in_window}

    print(json.dumps({"window": WINDOW, "bands": out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
