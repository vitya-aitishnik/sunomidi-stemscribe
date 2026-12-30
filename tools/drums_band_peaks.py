"""Пики по полосам в размеченном такте: где бочка, где снейр, где хэт.

Владелец: 0:55 — кик, снейр, кик-кик, снейр, хэт восьмыми.
Печатает времена пиков в каждой полосе отдельно, чтобы увидеть, что детектор
по всему стему пропускает (он нашёл всего 4 удара за 4.6 с).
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
    "kick_40_100": (40.0, 100.0),
    "snare_150_600": (150.0, 600.0),
    "hat_6000_16000": (6000.0, 16000.0),
}


def bandpass(mono, sr, lo, hi):
    nyq = sr / 2.0
    sos = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
    return sosfiltfilt(sos, mono)


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)

    out = {}
    for name, (lo, hi) in BANDS.items():
        filtered = bandpass(mono, sr, lo, hi)
        env = np.abs(librosa.stft(filtered, n_fft=1024, hop_length=HOP)).sum(axis=0)
        times = librosa.frames_to_time(np.arange(env.size), sr=sr, hop_length=HOP)
        in_window = (times >= WINDOW[0]) & (times <= WINDOW[1])
        segment = env[in_window]
        seg_times = times[in_window]
        threshold = np.percentile(env, 75)
        peaks = []
        for i in range(1, len(segment) - 1):
            if segment[i] >= threshold and segment[i] >= segment[i - 1] and segment[i] > segment[i + 1]:
                if not peaks or seg_times[i] - peaks[-1][0] > 0.10:
                    peaks.append((float(seg_times[i]), float(segment[i])))
        out[name] = {
            "count": len(peaks),
            "times": [round(t, 2) for t, _ in peaks],
            "relative_strength": [round(v / (segment.max() + 1e-12), 2) for _, v in peaks],
        }

    print(json.dumps({"window": WINDOW, "bands": out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
