"""Прототип относительной классификации барабанов + превью для проверки на слух.

Владелец описал стем: бочка акустическая (не низкая), снейр низкий по звучанию,
хэт очень высокий, ближе к шейкеру. Абсолютные пороги пайплайна это не ловят.
Здесь классы сравниваются внутри песни: кто в верхних перцентилях по своей полосе.

Пишет:
  - JSON с числом ударов по классам и медианами;
  - preview.mp3 — синтетические бочка/снейр/хэт в найденных местах, чтобы сравнить
    рисунок с оригиналом на слух.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
OUT = Path("/opt/data/cache/scratch")
HOP = 256
N_FFT = 2048

BANDS = {
    "kick": (40.0, 120.0),
    "snare": (120.0, 400.0),
    "mid": (400.0, 2000.0),
    "hat": (6000.0, 16000.0),
}


def percentile_rank(values: np.ndarray) -> np.ndarray:
    order = values.argsort().argsort()
    return order / max(len(values) - 1, 1)


def synth(kind: str, sr: int) -> np.ndarray:
    if kind == "kick":
        n = int(0.18 * sr)
        t = np.arange(n) / sr
        tone = np.sin(2 * np.pi * (90 * np.exp(-t * 18) + 45) * t) * np.exp(-t * 14)
        click = np.random.RandomState(1).randn(n) * np.exp(-t * 120) * 0.3
        return (tone + click) * 0.9
    if kind == "snare":
        n = int(0.16 * sr)
        t = np.arange(n) / sr
        rng = np.random.RandomState(2)
        noise = rng.randn(n) * np.exp(-t * 26) * 0.7
        tone = np.sin(2 * np.pi * 220 * t) * np.exp(-t * 30) * 0.5
        return noise + tone
    n = int(0.05 * sr)
    t = np.arange(n) / sr
    rng = np.random.RandomState(3)
    noise = rng.randn(n) * np.exp(-t * 90)
    high = np.diff(np.concatenate([[0.0], noise]))
    return high * 0.5


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    magnitude = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP)
    times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)

    window = 3
    rows = []
    for frame in frames:
        spectrum = magnitude[:, int(frame):int(frame) + window].sum(axis=1)
        total = float(spectrum.sum()) + 1e-12
        shares = {name: float(spectrum[(freqs >= lo) & (freqs < hi)].sum()) / total
                  for name, (lo, hi) in BANDS.items()}
        centroid = float((freqs * spectrum).sum() / total)
        rows.append({"start": float(frame) * HOP / sr, **shares, "centroid": centroid})

    kick = percentile_rank(np.array([r["kick"] for r in rows]))
    snare = percentile_rank(np.array([r["snare"] for r in rows]) * 0.6
                            + percentile_rank(np.array([r["mid"] for r in rows])) * 0.4)
    hat = percentile_rank(np.array([r["hat"] for r in rows]))

    kinds = []
    for index, row in enumerate(rows):
        scores = {"kick": kick[index], "snare": snare[index], "hat": hat[index]}
        kinds.append(max(scores, key=scores.get))

    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1

    preview = np.zeros(int(len(mono) / sr * sr) + sr)
    for row, kind in zip(rows, kinds):
        blip = synth(kind, sr)
        start = int(row["start"] * sr)
        end = min(start + len(blip), len(preview))
        preview[start:end] += blip[: end - start] * 0.7
    preview = preview / max(1e-9, np.abs(preview).max()) * 0.9
    sf.write(OUT / "drums_preview.wav", preview.astype(np.float32), sr)

    medians = {}
    for kind in counts:
        subset = [r for r, k in zip(rows, kinds) if k == kind]
        medians[kind] = {
            "kick_share": round(float(np.median([r["kick"] for r in subset])), 3),
            "snare_share": round(float(np.median([r["snare"] for r in subset])), 3),
            "hat_share": round(float(np.median([r["hat"] for r in subset])), 3),
            "centroid": round(float(np.median([r["centroid"] for r in subset])), 0),
        }

    print(json.dumps({"onsets": len(rows), "counts": counts, "medians": medians},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
