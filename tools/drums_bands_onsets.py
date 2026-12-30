"""Барабаны по полосам: атаки ищутся не в миксе стема, а в каждой полосе отдельно.

Если бочка акустическая и не низкая, а хэт похож на шейкер, общий onset-детектор
находит один удар, где на самом деле два слоя. Разделяем по полосам и ищем атаки
независимо: низ (бочка), низ-середина (снейр), верх (хэт/шейкер).

Пишет preview.mp3: три синтетических слоя, чтобы сравнить рисунок на слух.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
OUT = Path("/opt/data/cache/scratch")
HOP = 256

PCT = {'kick': 90.0, 'snare': 85.0, 'hat': 85.0}
WAIT = 4

BANDS = {
    "kick": (40.0, 130.0),
    "snare": (130.0, 450.0),
    "hat": (6000.0, 16000.0),
}


def bandpass(mono: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    nyq = sr / 2.0
    sos = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
    return sosfiltfilt(sos, mono)


def synth(kind: str, sr: int) -> np.ndarray:
    rng = np.random.RandomState(abs(hash(kind)) % 2 ** 31)
    if kind == "kick":
        n = int(0.16 * sr)
        t = np.arange(n) / sr
        return (np.sin(2 * np.pi * (100 * np.exp(-t * 20) + 55) * t)
                * np.exp(-t * 16) + 0.2 * rng.randn(n) * np.exp(-t * 120))
    if kind == "snare":
        n = int(0.15 * sr)
        t = np.arange(n) / sr
        return (rng.randn(n) * np.exp(-t * 28) * 0.6
                + np.sin(2 * np.pi * 200 * t) * np.exp(-t * 35) * 0.5)
    n = int(0.05 * sr)
    t = np.arange(n) / sr
    return np.diff(np.concatenate([[0.0], rng.randn(n) * np.exp(-t * 90)])) * 0.5


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)

    hits: dict[str, list[float]] = {}
    for name, (lo, hi) in BANDS.items():
        filtered = bandpass(mono, sr, lo, hi)
        env = librosa.onset.onset_strength(y=filtered, sr=sr, hop_length=HOP)
        delta = float(np.percentile(env, PCT[name])) if env.size else 0.0
        frames = librosa.onset.onset_detect(
            onset_envelope=env, sr=sr, hop_length=HOP,
            delta=max(delta, 1e-6), wait=WAIT, pre_max=4, post_max=4,
        )
        times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)
        hits[name] = sorted(float(t) for t in times)

    preview = np.zeros(len(mono) + sr)
    for name, times in hits.items():
        for t in times:
            blip = synth(name, sr)
            start = int(t * sr)
            end = min(start + len(blip), len(preview))
            preview[start:end] += blip[: end - start] * (0.7 if name != "hat" else 0.35)
    preview = preview / max(1e-9, np.abs(preview).max()) * 0.9
    sf.write(OUT / "drums_bands_preview.wav", preview.astype(np.float32), sr)

    print(json.dumps({
        "counts": {name: len(times) for name, times in hits.items()},
        "first_kick": hits["kick"][:8],
        "first_snare": hits["snare"][:8],
        "first_hat": hits["hat"][:8],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
