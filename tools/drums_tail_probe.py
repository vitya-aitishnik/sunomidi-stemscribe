"""Бочка, снейр, хэт по «хвосту» полосы: что осталось через 40–100 мс после атаки.

Акустическая бочка держит низ дольше, чем тарелка: у тарелки низ только на атаке.
Поэтому класс определяется не тем, как удар выглядит в момент атаки, а тем, что
от полосы остаётся через 40–100 мс.

Пишет preview.mp3 для проверки на слух.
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

KICK_LOW_RANK = 0.78
KICK_BALANCE_RANK = 0.60
SNARE_BODY_RANK = 0.70

KICK_BAND = (40.0, 130.0)
SNARE_BAND = (130.0, 450.0)
HAT_BAND = (6000.0, 16000.0)


def band_energy(magnitude, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    return magnitude[mask].sum(axis=0)


def synth(kind: str, sr: int) -> np.ndarray:
    rng = np.random.RandomState(abs(hash(kind)) % 2 ** 31)
    if kind == "kick":
        n = int(0.16 * sr)
        t = np.arange(n) / sr
        return (np.sin(2 * np.pi * (100 * np.exp(-t * 20) + 55) * t)
                * np.exp(-t * 16) + 0.15 * rng.randn(n) * np.exp(-t * 120))
    if kind == "snare":
        n = int(0.15 * sr)
        t = np.arange(n) / sr
        return (rng.randn(n) * np.exp(-t * 28) * 0.6
                + np.sin(2 * np.pi * 200 * t) * np.exp(-t * 35) * 0.5)
    n = int(0.06 * sr)
    t = np.arange(n) / sr
    return np.diff(np.concatenate([[0.0], rng.randn(n) * np.exp(-t * 70)])) * 0.5


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    magnitude = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    fps = sr / HOP

    low = band_energy(magnitude, freqs, *KICK_BAND)
    body = band_energy(magnitude, freqs, *SNARE_BAND)
    high = band_energy(magnitude, freqs, *HAT_BAND)

    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP)

    # хвост: среднее по 40–100 мс после атаки, отнесённое к пику на атаке
    tail_lo = max(1, int(0.100 * fps))
    tail_hi = max(tail_lo + 1, int(0.040 * fps) + tail_lo)

    rows = []
    for frame in frames:
        frame = int(frame)
        attack_lo = low[frame:frame + 3].max() + 1e-12
        attack_body = body[frame:frame + 3].max() + 1e-12
        attack_high = high[frame:frame + 3].max() + 1e-12
        decay_lo = low[frame + tail_lo:frame + tail_hi].mean() / attack_lo if frame + tail_hi < len(low) else 0.0
        decay_body = body[frame + tail_lo:frame + tail_hi].mean() / attack_body if frame + tail_hi < len(body) else 0.0
        rows.append({
            "start": frame * HOP / sr,
            "low_attack": float(attack_lo),
            "body_attack": float(attack_body),
            "high_attack": float(attack_high),
            "low_tail": float(decay_lo),
            "body_tail": float(decay_body),
            "low_over_high": float(np.log10(attack_lo / attack_high + 1e-12)),
        })

    def rank(key):
        values = np.array([r[key] for r in rows])
        order = values.argsort().argsort()
        return order / max(len(values) - 1, 1)

    low_rank = rank("low_tail")
    balance_rank = rank("low_over_high")
    body_rank = rank("body_tail")

    kinds = []
    for index in range(len(rows)):
        is_kick = low_rank[index] >= KICK_LOW_RANK and balance_rank[index] >= KICK_BALANCE_RANK
        if is_kick:
            kinds.append("kick")
        elif body_rank[index] >= SNARE_BODY_RANK:
            kinds.append("snare")
        else:
            kinds.append("hat")

    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1

    preview = np.zeros(len(mono) + sr)
    for row, kind in zip(rows, kinds):
        blip = synth(kind, sr)
        start = int(row["start"] * sr)
        end = min(start + len(blip), len(preview))
        preview[start:end] += blip[: end - start] * (0.35 if kind == "hat" else 0.8)
    preview = preview / max(1e-9, np.abs(preview).max()) * 0.9
    sf.write(OUT / "drums_tail_preview.wav", preview.astype(np.float32), sr)

    medians = {}
    for kind in counts:
        subset = [r for r, kk in zip(rows, kinds) if kk == kind]
        medians[kind] = {
            "low_tail": round(float(np.median([r["low_tail"] for r in subset])), 3),
            "body_tail": round(float(np.median([r["body_tail"] for r in subset])), 3),
            "low_over_high_db": round(float(np.median([r["low_over_high"] for r in subset])), 2),
        }

    print(json.dumps({"onsets": len(rows), "counts": counts, "medians": medians},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
