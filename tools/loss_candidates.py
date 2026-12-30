"""Кандидатный проход: что даёт снижение порогов basic-pitch.

Вопрос Kimi: остаются ли атаки в активациях, если порог снизить — то есть
теряет ли их модель или их теряет постобработка. Ничего не пишет в пайплайн.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

STEM = Path("out_track2_two_strict/track2/stems/htdemucs_6s/guitar.wav")
HOP = 0.010
TOL = 0.050

GRID = [
    (0.5, 0.3, 50.0),   # текущие настройки пайплайна
    (0.3, 0.2, 30.0),
    (0.2, 0.15, 20.0),
]


def uniq(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def missed(ref, midi, tol=TOL):
    if midi.size == 0:
        return int(ref.size)
    return int((np.abs(ref[:, None] - midi[None, :]).min(axis=1) > tol).sum())


def main() -> int:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    rows = []
    for onset_thr, frame_thr, min_ms in GRID:
        with contextlib.redirect_stdout(sys.stderr):
            _, _, events = predict(
                STEM, ICASSP_2022_MODEL_PATH,
                onset_threshold=onset_thr, frame_threshold=frame_thr,
                minimum_note_length=min_ms,
            )
        starts = uniq([float(e[0]) for e in events])
        rows.append({
            "onset_threshold": onset_thr,
            "frame_threshold": frame_thr,
            "min_note_ms": min_ms,
            "notes": len(events),
            "onset_groups": int(starts.size),
            "missed_onsets": missed(ref, starts),
            "missed_share": round(missed(ref, starts) / ref.size, 3),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    out = {"audio_onsets": int(ref.size), "grid": rows}
    Path("cache_scratch_candidates.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
