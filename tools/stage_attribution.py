"""Какая стадия нормализации съедает атаки: отключаем по одной.

Один и тот же вход (модель + правила M4), затем humanize с выключенным одним
правилом за раз. Считаем, сколько аудио-атак остаётся объяснённым.
Пайплайн не меняет.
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


def with_changes(base: Settings, *, humanize_changes=None, guitar_policy=None) -> Settings:
    human = base.humanize
    if humanize_changes:
        human = dataclasses.replace(human, **humanize_changes)
    policies = dict(base.stem_policies.policies)
    if guitar_policy:
        policies["guitar"] = dataclasses.replace(policies["guitar"], **guitar_policy)
    return dataclasses.replace(
        base,
        humanize=human,
        stem_policies=dataclasses.replace(base.stem_policies, policies=policies),
    )


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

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

    variants = [
        ("baseline", {}, {}),
        ("MERGE выкл (порог 2 мс)", {"merge_share": 0.01, "merge_min_s": 0.001, "merge_max_s": 0.002}, {}),
        ("MIN_GAP выкл", {"min_gap_share": 0.001, "min_gap_min_s": 0.0005, "min_gap_max_s": 0.001}, {}),
        ("DEBRIS выкл (порог тишины 0)", {"quiet_percentile": 0.0}, {}),
        ("DROP-SHORT выкл", {"drop_short": "off"}, {}),
        ("KEY FILTER выкл", {}, {"key_filter": "off"}),
        ("MIN_DUR минимум (play_speed 2.0)", {}, {"play_speed": 2.0}),
        ("склейка по velocity выкл (soft 0, hard 1)", {"merge_velocity_soft": 0, "merge_velocity_hard": 1, "merge_hard_gap_s": 0.001}, {}),
        ("склейка полностью выкл", {"merge_share": 0.01, "merge_min_s": 0.001, "merge_max_s": 0.002, "merge_velocity_soft": 0, "merge_velocity_hard": 1, "merge_hard_gap_s": 0.001, "min_gap_share": 0.001, "min_gap_min_s": 0.0005, "min_gap_max_s": 0.001}, {}),
        ("всё выключено", {
            "merge_share": 0.01, "merge_min_s": 0.001, "merge_max_s": 0.002,
            "min_gap_share": 0.001, "min_gap_min_s": 0.0005, "min_gap_max_s": 0.001,
            "quiet_percentile": 0.0, "drop_short": "off",
        }, {"key_filter": "off"}),
    ]

    rows = []
    for label, hc, gp in variants:
        settings = with_changes(base, humanize_changes=hc, guitar_policy=gp)
        work = copy.deepcopy(notes)
        stats = humanize(work, bpm=analysis.bpm, analysis=analysis, settings=settings)
        row = stats.stems["guitar"]
        alive = [n for n in work if not n.rejected]
        onsets = uniq([n.start for n in alive])
        m = missed(ref, onsets)
        rows.append({
            "variant": label,
            "notes": len(alive),
            "onset_groups": int(onsets.size),
            "missed": m,
            "missed_share": round(m / ref.size, 3),
            "merged_v": row["merged_velocity"],
            "merged_gap": row["merged_gap"],
            "merged_min_gap": row["merged_min_gap"],
            "deleted": row["deleted"],
            "dropped_short": row["dropped_short"],
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    out = {"audio_onsets": int(ref.size), "input_notes": len(notes), "rows": rows}
    Path("cache_scratch_attribution.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
