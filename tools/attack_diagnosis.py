"""Почему атака «не объяснена»: ноты нет вообще или нота звучит без переатаки.

Для каждого аудио-onset без MIDI-атаки в ±50 мс проверяем, звучит ли в этот момент
какая-нибудь нота. Два разных диагноза: «модель не извлекла» и «нота есть, но
переатака склеена с предыдущей».
"""
from __future__ import annotations

import copy
import dataclasses
import json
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


def uniq(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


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


def diagnose(notes, ref):
    starts = uniq([n.start for n in notes])
    iv = np.array([[n.start, n.end] for n in notes], dtype=float).reshape(-1, 2)
    unexplained = []
    for t in ref:
        if starts.size and np.abs(starts - t).min() <= TOL:
            continue
        sounding = bool(((iv[:, 0] <= t) & (iv[:, 1] > t)).any()) if iv.size else False
        unexplained.append((float(t), sounding))
    total = len(unexplained)
    sounding_count = sum(1 for _, s in unexplained if s)
    return {
        "notes": len(notes),
        "onsets": int(starts.size),
        "unexplained": total,
        "note_sounding_no_reattack": sounding_count,
        "no_note_at_all": total - sounding_count,
        "times_no_note": [round(t, 2) for t, s in unexplained if not s][:20],
    }


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    base = Settings()
    model_notes = predict_notes(STEM, base.melodic, stem="guitar")
    after_m4 = merge_fragments(
        sort_notes(flag_register(
            drop_short_notes(model_notes, base.melodic.min_note_s), "guitar", base.melodic)),
        base.melodic,
    )
    after_m4 = [n for n in after_m4 if not n.rejected]
    calibrate_velocities(after_m4, base.velocity)

    analysis = analysis_from_meta()
    work = copy.deepcopy(after_m4)
    humanize(work, bpm=analysis.bpm, analysis=analysis, settings=base)
    final = [n for n in work if not n.rejected]

    out = {
        "audio_onsets": int(ref.size),
        "model": diagnose([n for n in model_notes if not n.rejected] if any(
            n.rejected for n in model_notes) else model_notes, ref),
        "after_m4": diagnose(after_m4, ref),
        "after_humanize": diagnose(final, ref),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path("cache_scratch_diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
