"""Бас: основной тон (pyin) + разрезы по аудио-атакам.

Повторный удар той же ноты не меняет высоту, поэтому один pyin его не видит —
именно это дало 37 % пропуска. Добавляем разрезы там, где аудио-детектор нашёл
атаку внутри звучащей ноты.

Оценка честная: разрезы ставятся по детектору A, а результат меряется и по A,
и по независимому B (backtrack). По A цифра завышена по построению, по B — нет.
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
        if not np.isfinite(p) or not v:
            if start is not None and last_t is not None and t - last_t > join_gap_s:
                notes.append([start, last_t, pitch_sum / max(pitch_n, 1)])
                start = None
                pitch_n = 0
                pitch_sum = 0.0
            continue
        if start is None:
            start, last_pitch = t, p
            pitch_sum, pitch_n = p, 1
        elif abs(p - last_pitch) > pitch_tol:
            notes.append([start, t, pitch_sum / max(pitch_n, 1)])
            start, pitch_sum, pitch_n = t, p, 1
            last_pitch = p
        else:
            pitch_sum += p
            pitch_n += 1
            last_pitch = p
        last_t = t
    if start is not None and last_t is not None:
        notes.append([start, last_t, pitch_sum / max(pitch_n, 1)])
    return [n for n in notes if n[1] - n[0] >= min_len_s]


def split_by_onsets(notes, onsets, margin_s):
    out = []
    for start, end, pitch in notes:
        inner = [t for t in onsets if start + margin_s < t < end - margin_s]
        prev = start
        for t in inner:
            out.append((prev, t, pitch))
            prev = t
        out.append((prev, end, pitch))
    return out


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    onsets_a = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))
    onsets_b = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time",
        backtrack=True, delta=0.08, wait=3)))

    f0, voiced_flag, _ = librosa.pyin(
        mono, fmin=30.0, fmax=220.0, sr=sr, hop_length=PYIN_HOP,
        frame_length=2048, fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=PYIN_HOP)
    with np.errstate(invalid="ignore"):
        midi = librosa.hz_to_midi(f0)

    base = segment_notes(times, midi, voiced_flag, min_len_s=0.04, join_gap_s=0.03)

    rows = []
    def report(label, notes):
        starts = uniq([n[0] for n in notes])
        share_a = round(missed(onsets_a, starts) / onsets_a.size, 3)
        share_b = round(missed(onsets_b, starts) / onsets_b.size, 3)
        rows.append({"variant": label, "notes": len(notes),
                     "attack_groups": int(starts.size),
                     "missed_a": missed(onsets_a, starts), "share_a": share_a,
                     "missed_b": missed(onsets_b, starts), "share_b": share_b})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    report("pyin без разрезов", base)
    for margin in (0.05, 0.08, 0.12):
        report(f"pyin + разрезы по атакам (запас {int(margin*1000)} мс)",
               split_by_onsets(base, onsets_a, margin))

    print(json.dumps({"attacks_a": int(onsets_a.size),
                      "attacks_b": int(onsets_b.size)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
