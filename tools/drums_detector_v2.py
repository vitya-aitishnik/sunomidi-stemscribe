"""Детектор барабанов v2: спектральный поток по полосам с локальным порогом.

Идея: считать не энергию полосы (она шумит), а её прирост — поток. Порог берётся
от локального среднего потока, а не от всего файла, поэтому тихие хэты не тонут,
а бочка не тянет за собой всё.

Проверка — по разметке владельца в такте 0:55:
    кики   55.08, 56.68, 57.08, 58.28
    снейры 55.88, 57.48
    хэты   каждые 0.40 с от 54.28 до 58.28
Печатает точность/полноту по классам для сетки параметров и лучший вариант.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
HOP = 128
N_FFT = 2048
TOL = 0.04

BANDS = {
    "kick": (40.0, 110.0),
    "snare": (150.0, 600.0),
    "hat": (6000.0, 16000.0),
}

LABELS = {
    "kick": [55.08, 56.68, 57.08, 58.28],
    "snare": [55.88, 57.48],
    "hat": [round(54.28 + 0.40 * i, 2) for i in range(11)],
}

GRID = {
    "factor": [1.5, 2.0, 3.0, 4.0, 6.0],
    "refractory": [0.04, 0.08],
}


def band_flux(magnitude, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    band = magnitude[mask].sum(axis=0)
    log = np.log1p(band * 1000.0)
    flux = np.diff(log, prepend=log[0])
    return np.maximum(flux, 0.0)


def rolling_mean(values, frames):
    kernel = np.ones(frames) / frames
    return np.convolve(values, kernel, mode="same")


def pick(flux, times, factor, refractory):
    local = rolling_mean(flux, max(3, int(0.30 * (len(times) / max(times[-1], 1e-9)))))
    threshold = local * factor
    found = []
    for index in range(1, len(flux) - 1):
        if flux[index] < threshold[index]:
            continue
        if flux[index] < flux[index - 1] or flux[index] < flux[index + 1]:
            continue
        if found and times[index] - found[-1][0] < refractory:
            if flux[index] > flux[found[-1][1]]:
                found[-1] = (times[index], index)
            continue
        found.append((float(times[index]), index))
    return found


def score(detected, labels):
    if not labels:
        return {"precision": 0.0, "recall": 0.0, "hit": 0}
    hits = 0
    for label in labels:
        if any(abs(t - label) <= TOL for t in detected):
            hits += 1
    false = sum(1 for t in detected if not any(abs(t - l) <= TOL for l in labels))
    precision = hits / max(len(detected), 1)
    return {"precision": round(precision, 3), "recall": round(hits / len(labels), 3),
            "hit": hits, "detected": len(detected), "false_in_window": false}


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    magnitude = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=sr, hop_length=HOP)

    fluxes = {name: band_flux(magnitude, freqs, lo, hi)
              for name, (lo, hi) in BANDS.items()}

    window = (54.0, 59.0)
    rows = []
    for factor in GRID["factor"]:
        for refractory in GRID["refractory"]:
            per_band = {}
            for name, flux in fluxes.items():
                found = pick(flux, times, factor, refractory)
                windowed = [t for t, _ in found if window[0] <= t <= window[1]]
                per_band[name] = {
                    "total": len(found),
                    "score": score(windowed, LABELS[name]),
                    "times": [round(t, 2) for t in windowed],
                }
            rows.append({"factor": factor, "refractory": refractory, "bands": per_band})
            print(json.dumps({"factor": factor, "refractory": refractory,
                              "kick": per_band["kick"]["score"],
                              "snare": per_band["snare"]["score"],
                              "hat": per_band["hat"]["score"]}, ensure_ascii=False),
                  flush=True)

    best = max(rows, key=lambda r: (r["bands"]["kick"]["score"]["hit"]
                                    + r["bands"]["snare"]["score"]["hit"]
                                    + r["bands"]["hat"]["score"]["hit"]))
    print(json.dumps({"best": {"factor": best["factor"],
                               "refractory": best["refractory"],
                               "bands": {k: {"total": v["total"], "score": v["score"],
                                             "times": v["times"]}
                                         for k, v in best["bands"].items()}}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
