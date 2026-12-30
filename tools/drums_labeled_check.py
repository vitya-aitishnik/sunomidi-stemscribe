"""Разбор размеченного куска: что за удар в 0:55 и чем он отличается в цифрах.

Владелец назвал рисунок: кик, снейр, кик-кик, снейр, хэт восьмыми, есть сбивки.
Печатает каждый удар в окне с признаками по полосам, чтобы увидеть, какой
признак отделяет кик от низкого снейра.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
HOP = 256
N_FFT = 2048
WINDOW = (54.4, 59.0)


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    magnitude = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    fps = sr / HOP

    def band(lo, hi):
        mask = (freqs >= lo) & (freqs < hi)
        return magnitude[mask].sum(axis=0)

    bands = {
        "sub_40_100": band(40, 100),
        "low_100_250": band(100, 250),
        "mid_250_800": band(250, 800),
        "hi_800_3000": band(800, 3000),
        "air_6000_16000": band(6000, 16000),
    }

    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=HOP,
        delta=float(np.percentile(env, 60)), wait=2, pre_max=3, post_max=3,
    )
    times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)

    rows = []
    for frame, t in zip(frames, times):
        if not (WINDOW[0] <= t <= WINDOW[1]):
            continue
        frame = int(frame)
        spectrum = magnitude[:, frame:frame + 3].sum(axis=1)
        total = float(spectrum.sum()) + 1e-12
        shares = {name: round(float(spectrum[(freqs >= lo) & (freqs < hi)].sum()) / total, 3)
                  for name, (lo, hi) in {
                      "sub": (40, 100), "low": (100, 250), "mid": (250, 800),
                      "hi": (800, 3000), "air": (6000, 16000)}.items()}
        centroid = float((freqs * spectrum).sum() / total)

        # шумность среднего участка: геом/арифм по 800–3000 Гц
        mid_band = spectrum[(freqs >= 800) & (freqs < 3000)] + 1e-12
        flatness = float(np.exp(np.log(mid_band).mean()) / mid_band.mean())

        # хвост низа через 50–100 мс
        tail_lo = int(frame + 0.050 * fps)
        tail_hi = int(frame + 0.100 * fps)
        decay = float(bands["sub_40_100"][tail_lo:tail_hi].mean()
                      / (bands["sub_40_100"][frame:frame + 3].max() + 1e-12))
        rows.append({
            "time": round(float(t), 2),
            "centroid": round(centroid),
            "flatness": round(flatness, 2),
            "sub_tail": round(decay, 3),
            **shares,
        })

    print(json.dumps({"window": WINDOW, "hits": rows}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
