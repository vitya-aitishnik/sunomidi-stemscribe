"""Бас не через basic-pitch, а по основному тону (pyin) + сегментация.

basic-pitch на басу переоценивает ноты вдвое (553 группы атак на 312 ударов),
а уборка потом схлопывает всё в ~150 нот. Для монофонического баса честнее
тянуть f0 и резать на ноты по смене высоты и паузам.

Меряет: ноты, группы атак, пропущенные аудио-атаки.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_t5/track5/stems/htdemucs_ft/bass.wav")
HOP = 0.010
TOL = 0.050
PYIN_HOP = 256


def uniq(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def missed(ref, starts, tol=TOL):
    if starts.size == 0:
        return int(ref.size)
    return int((np.abs(ref[:, None] - starts[None, :]).min(axis=1) > tol).sum())


def segment_notes(times, midi, voiced, *, min_len_s, join_gap_s, pitch_tol=0.6):
    notes = []
    start = None
    pitch_sum = 0.0
    pitch_n = 0
    last_t = None
    last_pitch = None
    for t, p, v in zip(times, midi, voiced):
        if not v or p is None or np.isnan(p):
            if start is not None and last_t is not None and t - last_t > join_gap_s:
                notes.append((start, last_t, pitch_sum / max(pitch_n, 1)))
                start = None
                pitch_n = 0
                pitch_sum = 0.0
            continue
        if start is None:
            start, last_pitch = t, p
            pitch_sum, pitch_n = p, 1
        elif abs(p - last_pitch) > pitch_tol:
            notes.append((start, t, pitch_sum / max(pitch_n, 1)))
            start, pitch_sum, pitch_n = t, p, 1
            last_pitch = p
        else:
            pitch_sum += p
            pitch_n += 1
            last_pitch = p
        last_t = t
    if start is not None and last_t is not None:
        notes.append((start, last_t, pitch_sum / max(pitch_n, 1)))
    return [n for n in notes if n[1] - n[0] >= min_len_s]


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    f0, voiced_flag, _ = librosa.pyin(
        mono, fmin=30.0, fmax=220.0, sr=sr, hop_length=PYIN_HOP,
        frame_length=2048, fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=PYIN_HOP)
    midi = librosa.hz_to_midi(np.where(np.isnan(f0), 1.0, f0))
    midi = np.where(np.isnan(f0), np.nan, midi)

    rows = []
    for join_gap_s in (0.03, 0.05, 0.08):
        for min_len_s in (0.04, 0.08):
            notes = segment_notes(times, midi, voiced_flag,
                                  min_len_s=min_len_s, join_gap_s=join_gap_s)
            starts = uniq([n[0] for n in notes])
            m = missed(ref, starts)
            rows.append({
                "join_gap_ms": int(join_gap_s * 1000),
                "min_len_ms": int(min_len_s * 1000),
                "notes": len(notes),
                "attack_groups": int(starts.size),
                "missed": m,
                "missed_share": round(m / ref.size, 3),
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    print(json.dumps({"audio_attacks": int(ref.size)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
