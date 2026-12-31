"""Сколько атак возвращает ослабление склейки на гитаре.

Берёт один и тот же набор нот (модель + правила M4), прогоняет humanize с разными
настройками склейки и считает, сколько аудио-атак объяснено в результате.
Пайплайн не меняет, только меряет.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from sunomidi_stemscribe.config import Settings, StemPolicy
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


def missed(ref, midi, tol=TOL):
    if midi.size == 0:
        return int(ref.size)
    return int((np.abs(ref[:, None] - midi[None, :]).min(axis=1) > tol).sum())


def build_analysis() -> AnalysisResult:
    meta = json.loads(META.read_text())
    tempo = meta["tempo"]
    key = meta["key"]
    return AnalysisResult(
        bpm=float(tempo["bpm"]),
        beats=tuple(float(b) for b in tempo["beats"]),
        downbeats=tuple(float(b) for b in tempo["downbeats"]),
        time_signature=tuple(tempo["time_signature"]),
        key=KeyEstimate(tonic=key["tonic"], mode=key["mode"], confidence=float(key["confidence"])),
        duration=float(meta["source"]["duration"]),
        bpm_mean=float(tempo.get("bpm_mean", tempo["bpm"])),
    )


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    base_settings = Settings()
    notes = predict_notes(STEM, base_settings.melodic, stem="guitar")
    notes = merge_fragments(sort_notes(flag_register(
        drop_short_notes(notes, base_settings.melodic.min_note_s), "guitar", base_settings.melodic)),
        base_settings.melodic)
    notes = [n for n in notes if not n.rejected]
    calibrate_velocities(notes, base_settings.velocity)
    analysis = build_analysis()

    variants = [
        ("baseline (play_speed 1.5, vel 12)", {}, None),
        ("play_speed 1.0, vel 12", {"play_speed": 1.0}, 12),
        ("play_speed 1.0, vel 8", {"play_speed": 1.0}, 8),
        ("play_speed 1.0, vel 6", {"play_speed": 1.0}, 6),
        ("play_speed 1.0, склейка по velocity выкл", {"play_speed": 1.0}, 0),
    ]

    rows = []
    for label, policy_kw, vel_soft in variants:
        base = Settings()
        policies = dict(base.stem_policies.policies)
        if policy_kw:
            current = policies["guitar"]
            policies["guitar"] = dataclasses.replace(
                current, play_speed=policy_kw.get("play_speed", current.play_speed)
            )
        stem_policies = dataclasses.replace(base.stem_policies, policies=policies)
        humanize_settings = base.humanize
        if vel_soft is not None:
            humanize_settings = dataclasses.replace(
                humanize_settings, merge_velocity_soft=vel_soft
            )
        settings = dataclasses.replace(
            base, stem_policies=stem_policies, humanize=humanize_settings
        )
        work = copy.deepcopy(notes)
        stats = humanize(work, bpm=analysis.bpm, analysis=analysis, settings=settings)
        kept = [n for inst in getattr(stats, "tracks", {}).values() for n in inst] if False else None
        # humanize правит список на месте: считаем по нему
        alive = [n for n in work if not n.rejected]
        onsets = uniq([n.start for n in alive])
        m = missed(ref, onsets)
        rows.append({
            "variant": label,
            "notes": len(alive),
            "onset_groups": int(onsets.size),
            "missed": m,
            "missed_share": round(m / ref.size, 3),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    out = {"audio_onsets": int(ref.size), "input_notes": len(notes), "rows": rows}
    Path("cache_scratch_merge.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
