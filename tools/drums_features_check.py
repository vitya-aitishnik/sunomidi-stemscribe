"""Почему классификатор барабанов видит только хэты.

Считает признаки каждой атаки теми же функциями, что и пайплайн, и печатает
таблицу: сколько атак какой класс получил, медианные признаки по классам,
и признаки самых «низких» атак (где энергия в полосе бочки максимальна).
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.drums import _scores, band_masks, classify, features_at

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")


def main() -> int:
    settings = Settings()
    ds = settings.drums
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)

    n_fft = 2048
    magnitude = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=ds.hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    fps = sr / ds.hop_length

    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=ds.hop_length)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=ds.hop_length)
    times = librosa.frames_to_time(frames, sr=sr, hop_length=ds.hop_length)

    masks = band_masks(freqs, ds)
    feats = [
        features_at(magnitude, freqs, int(f), mono, sr, ds,
                    masks=masks, start=float(t), fps=fps)
        for f, t in zip(frames, times)
    ]

    kinds: dict[str, int] = {}
    for feat in feats:
        kind, _ = classify(feat, ds)
        kinds[kind] = kinds.get(kind, 0) + 1

    def median(values):
        return round(float(np.median(values)), 3) if values else None

    by_class: dict[str, dict] = {}
    for feat in feats:
        kind, _ = classify(feat, ds)
        entry = by_class.setdefault(kind, {"kick_share": [], "body_share": [],
                                           "mid_share": [], "high_share": [],
                                           "centroid": [], "flatness": []})
        entry["kick_share"].append(feat.kick_share)
        entry["body_share"].append(feat.body_share)
        entry["mid_share"].append(feat.mid_share)
        entry["high_share"].append(feat.high_share)
        entry["centroid"].append(feat.centroid_hz)
        entry["flatness"].append(feat.flatness)

    summary = {kind: {key: median(values) for key, values in entry.items()}
               for kind, entry in by_class.items()}

    lowest = sorted(feats, key=lambda f: -f.kick_share)[:6]
    lowest_rows = []
    for feat in lowest:
        scores = _scores(feat, ds)
        lowest_rows.append({
            "time": round(feat.start, 2),
            "kick_share": round(feat.kick_share, 3),
            "body_share": round(feat.body_share, 3),
            "centroid": round(feat.centroid_hz, 1),
            "flatness": round(feat.flatness, 3),
            "scores": {k: round(v, 3) for k, v in scores.items()},
        })

    print(json.dumps({
        "onsets": int(len(feats)),
        "classified": kinds,
        "medians_by_class": summary,
        "lowest_attacks": lowest_rows,
        "refs": {
            "kick_share_ref": ds.kick_share_ref,
            "kick_centroid_hz": ds.kick_centroid_hz,
            "snare_body_ref": ds.snare_body_ref,
            "hat_centroid_min_hz": ds.hat_centroid_min_hz,
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
