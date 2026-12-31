"""Проверка гипотезы: бас теряет ноты из-за склейки одинаковых высот.

Сравнивает три варианта на одном стеме:
  A — как сейчас (монофония + склейка фрагментов + уборка);
  B — без склейки фрагментов в M4;
  C — B плюс уборка без склейки одинаковых высот.
Мерит пропущенные аудио-атаки.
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
    enforce_monophony,
    flag_register,
    merge_fragments,
    predict_notes,
    sort_notes,
)
from sunomidi_stemscribe.rhythm import AnalysisResult, KeyEstimate

STEM = Path("out_t5/track5/stems/htdemucs_ft/bass.wav")
META = Path("out_t5/track5/meta.json")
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


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    settings = Settings()
    analysis = analysis_from_meta()
    model = predict_notes(STEM, settings.melodic, stem="bass")
    base = enforce_monophony(
        flag_register(drop_short_notes(model, settings.melodic.min_note_s),
                      "bass", settings.melodic),
        settings.melodic,
    )
    merged_m4 = merge_fragments(sort_notes(copy.deepcopy(base)), settings.melodic)
    no_merge_m4 = copy.deepcopy(base)
    calibrate_velocities(merged_m4, settings.velocity)
    calibrate_velocities(no_merge_m4, settings.velocity)

    relaxed = dataclasses.replace(
        settings,
        humanize=dataclasses.replace(
            settings.humanize,
            merge_velocity_soft=0,
            merge_velocity_hard=1,
            merge_hard_gap_s=0.001,
            merge_share=0.01,
            merge_min_s=0.001,
            merge_max_s=0.002,
            min_gap_share=0.001,
            min_gap_min_s=0.0005,
            min_gap_max_s=0.001,
        ),
    )

    variants = []
    for label, notes, cfg in (
        ("A как сейчас (M4 склеил)", copy.deepcopy(merged_m4), settings),
        ("B без склейки в M4", copy.deepcopy(no_merge_m4), settings),
        ("C без склейки в M4 и в уборке", copy.deepcopy(no_merge_m4), relaxed),
        ("D как A, но уборка без склейки", copy.deepcopy(merged_m4), relaxed),
    ):
        alive = [n for n in notes if not n.rejected]
        humanize(notes, bpm=analysis.bpm, analysis=analysis, settings=cfg)
        after = [n for n in notes if not n.rejected]
        starts_in = uniq([n.start for n in alive])
        starts_out = uniq([n.start for n in after])
        variants.append({
            "variant": label,
            "notes_in_humanize": len(alive),
            "notes_out": len(after),
            "missed_in": missed(ref, starts_in),
            "missed_out": missed(ref, starts_out),
            "missed_out_share": round(missed(ref, starts_out) / ref.size, 3),
        })
        print(json.dumps(variants[-1], ensure_ascii=False), flush=True)

    print(json.dumps({"audio_attacks": int(ref.size)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
