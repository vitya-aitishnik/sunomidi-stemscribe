"""Почему барабаны распознались только как хэты: раскладка энергии по полосам.

Считает, сколько атак попадает в низкую полосу (бочка, 30–100 Гц), среднюю
(снейр, 150–250 Гц) и высокую (хэт, 4–10 кГц), и как звучит стем в этих полосах.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_t5/track5/stems/htdemucs_ft/drums.wav")
HOP = 0.010


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))

    bands = {
        "kick_30_100": (30, 100),
        "lowmid_100_250": (100, 250),
        "snare_150_250": (150, 250),
        "body_250_2000": (250, 2000),
        "hat_4000_10000": (4000, 10000),
    }

    spectrum = np.abs(librosa.stft(mono, hop_length=hop, n_fft=2048))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    energy = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        energy[name] = float(spectrum[mask].sum())

    total = sum(energy.values())
    shares = {k: round(v / total, 4) for k, v in energy.items()}

    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop)

    hits = {name: 0 for name in bands}
    for frame in onsets:
        window = spectrum[:, frame:frame + 3]
        band_energy = {name: window[(freqs >= lo) & (freqs < hi)].sum()
                       for name, (lo, hi) in bands.items()}
        best = max(band_energy, key=band_energy.get)
        hits[best] += 1

    out = {
        "stem": str(STEM),
        "duration_s": round(len(mono) / sr, 2),
        "onsets": int(len(onsets)),
        "energy_share": shares,
        "onsets_by_dominant_band": hits,
        "level_db": {
            "peak": round(float(20 * np.log10(np.abs(mono).max() + 1e-12)), 1),
            "rms": round(float(20 * np.log10(np.sqrt((mono ** 2).mean()) + 1e-12)), 1),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
