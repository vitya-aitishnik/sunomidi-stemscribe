"""Кандидатный проход с фильтром по аудио-поддержке.

Порог 0.3/0.2 даёт 1599 нот и 25 пропущенных атак из 238 — но это мусор. Вопрос:
сколько нот останется, если оставить только те, у которых есть поддержка —
аудио-атака рядом или длительность выше порога.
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


def main() -> int:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    audio_on = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    with contextlib.redirect_stdout(sys.stderr):
        _, _, events = predict(STEM, ICASSP_2022_MODEL_PATH,
                               onset_threshold=0.3, frame_threshold=0.2,
                               minimum_note_length=30.0)
    events = sorted([(float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in events])

    rows = []
    for audio_tol_ms in (30, 50, 80):
        for min_len_ms in (0, 60, 100, 150):
            kept = []
            for start, end, pitch, amp in events:
                near = np.abs(audio_on - start).min() <= audio_tol_ms / 1000.0 if audio_on.size else False
                long_enough = (end - start) * 1000.0 >= min_len_ms
                if near or long_enough:
                    kept.append((start, end, pitch))
            starts = uniq([s for s, _, _ in kept])
            m = missed(audio_on, starts)
            rows.append({
                "audio_tol_ms": audio_tol_ms,
                "min_len_ms": min_len_ms,
                "notes": len(kept),
                "onset_groups": int(starts.size),
                "missed": m,
                "missed_share": round(m / audio_on.size, 3),
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    out = {"candidate_notes": len(events), "audio_onsets": int(audio_on.size), "rows": rows}
    Path("cache_scratch_candidate_filter.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
