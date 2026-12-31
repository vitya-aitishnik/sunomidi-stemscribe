"""Пробa reattack-прохода: резать звучащую ноту там, где модель видит удар той же высоты.

Идея: в пайплайне нет правила, создающего повторную атаку, поэтому 82 из 110
пропущенных атак — «нота тянется, удара нет». Активации basic-pitch эти удары видят.
Прототип: берём финальные ноты и onset-матрицу модели, ищем пик активации той же
высоты внутри ноты и разрезаем ноту на две.

Меряет: сколько атак объяснено до и после, сколько нот добавилось.
Пакет не меняет.
"""
from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.humanize import humanize
from sunomidi_stemscribe.melodic import (
    calibrate_velocities,
    drop_short_notes,
    flag_register,
    merge_fragments,
    predict_notes,
    sort_notes,
)
from sunomidi_stemscribe.rhythm import AnalysisResult, KeyEstimate

STEM = Path("out_track2_two_strict/track2/stems/htdemucs_6s/guitar.wav")
META = Path("out_track2_two_strict/track2/meta.json")
HOP = 0.010
TOL = 0.050
ACT_HOP = 256.0 / 22050.0
LOWEST_PITCH = 21  # basic-pitch: 88 клавиш от A0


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


def analysis_from_meta() -> AnalysisResult:
    meta = json.loads(META.read_text())
    t, k = meta["tempo"], meta["key"]
    return AnalysisResult(
        bpm=float(t["bpm"]),
        beats=tuple(float(b) for b in t["beats"]),
        downbeats=tuple(float(b) for b in t["downbeats"]),
        time_signature=tuple(t["time_signature"]),
        key=KeyEstimate(tonic=k["tonic"], mode=k["mode"], confidence=float(k["confidence"])),
        duration=float(meta["source"]["duration"]),
        bpm_mean=float(t["bpm_mean"]),
    )


def reattacks(notes, onset_matrix, *, act_min, min_gap_s, min_part_s):
    """Список (note_index, time) — где резать ноту."""
    cuts = []
    for index, note in enumerate(notes):
        row = note.pitch - LOWEST_PITCH
        if not 0 <= row < onset_matrix.shape[1]:
            continue
        lo = int(np.ceil((note.start + min_gap_s) / ACT_HOP))
        hi = int(np.floor((note.end - min_gap_s) / ACT_HOP))
        if hi - lo < 2:
            continue
        segment = onset_matrix[lo:hi + 1, row]
        frames = librosa.util.peak_pick(segment, pre_max=2, post_max=2, pre_avg=2,
                                        post_avg=2, delta=0.05, wait=2)
        best = None
        best_value = act_min
        for frame in frames:
            value = float(segment[frame])
            if value >= best_value:
                best, best_value = (lo + int(frame)) * ACT_HOP, value
        if best is None:
            continue
        if best - note.start < min_part_s or note.end - best < min_part_s:
            continue
        cuts.append((index, best, best_value))
    return cuts


def apply_cuts(notes, cuts):
    out = []
    cut_by_note: dict[int, list[tuple[float, float]]] = {}
    for index, when, value in cuts:
        cut_by_note.setdefault(index, []).append((when, value))
    for index, note in enumerate(notes):
        points = sorted(cut_by_note.get(index, []))
        start = note.start
        for when, _value in points:
            piece = copy.copy(note)
            piece.start = start
            piece.end = when
            out.append(piece)
            start = when
        tail = copy.copy(note)
        tail.start = start
        tail.end = note.end
        out.append(tail)
    return out


def main() -> int:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    with contextlib.redirect_stdout(sys.stderr):
        model_output, _, _ = predict(STEM, ICASSP_2022_MODEL_PATH)
    onsets = np.asarray(model_output["onset"])

    base = Settings()
    notes = predict_notes(STEM, base.melodic, stem="guitar")
    notes = merge_fragments(
        sort_notes(flag_register(
            drop_short_notes(notes, base.melodic.min_note_s), "guitar", base.melodic)),
        base.melodic,
    )
    notes = [n for n in notes if not n.rejected]
    calibrate_velocities(notes, base.velocity)

    analysis = analysis_from_meta()
    work = copy.deepcopy(notes)
    humanize(work, bpm=analysis.bpm, analysis=analysis, settings=base)
    final = [n for n in work if not n.rejected]
    base_starts = uniq([n.start for n in final])
    base_missed = missed(ref, base_starts)

    rows = []
    for act_min in (0.2, 0.3, 0.4, 0.5, 0.6):
        for min_gap_s, min_part_s in ((0.045, 0.045), (0.060, 0.060), (0.080, 0.080)):
            cuts = reattacks(final, onsets, act_min=act_min,
                             min_gap_s=min_gap_s, min_part_s=min_part_s)
            split = apply_cuts(final, cuts)
            starts = uniq([n.start for n in split])
            m = missed(ref, starts)
            rows.append({
                "act_min": act_min,
                "min_gap_ms": int(min_gap_s * 1000),
                "cuts": len(cuts),
                "notes": len(split),
                "missed": m,
                "recovered": base_missed - m,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    out = {
        "audio_onsets": int(ref.size),
        "baseline_notes": len(final),
        "baseline_missed": base_missed,
        "rows": rows,
    }
    Path("cache_scratch_reattack.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
