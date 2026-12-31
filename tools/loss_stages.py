"""Постадийная диагностика потерь на одном стеме: модель → правила M4 → постобработка.

Отвечает на вопрос «где именно теряются атаки», а не «виновата ли модель».
Ничего в пайплайне не меняет.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from sunomidi_stemscribe.config import Settings
from sunomidi_stemscribe.melodic import (
    calibrate_velocities,
    drop_short_notes,
    flag_register,
    merge_fragments,
    predict_notes,
    sort_notes,
)

STEM = Path("out_track2_two_strict/track2/stems/htdemucs_6s/guitar.wav")
MIDI = Path("out_track2_two_strict/track2/midi/guitar.mid")
HOP = 0.010
TOL = 0.050


def uniq(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def unexplained(ref, midi, tol=TOL):
    if midi.size == 0:
        return int(ref.size)
    d = np.abs(ref[:, None] - midi[None, :]).min(axis=1)
    return int((d > tol).sum())


def accepted(notes):
    return [n for n in notes if not n.rejected]


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))

    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    refs = {
        "onsets_default": uniq(np.asarray(librosa.onset.onset_detect(
            onset_envelope=env, sr=sr, hop_length=hop, units="time"))),
        "onsets_sensitive": uniq(np.asarray(librosa.onset.onset_detect(
            onset_envelope=env, sr=sr, hop_length=hop, units="time",
            delta=0.07, wait=3))),
        "onsets_backtrack": uniq(np.asarray(librosa.onset.onset_detect(
            onset_envelope=env, sr=sr, hop_length=hop, units="time", backtrack=True))),
    }

    settings = Settings()
    model = predict_notes(STEM, settings.melodic, stem="guitar")
    stages = {"model": list(model)}
    s1 = drop_short_notes(list(model), settings.melodic.min_note_s)
    stages["after_drop_short"] = accepted(s1)
    s2 = flag_register(s1, "guitar", settings.melodic)
    stages["after_register_flag"] = accepted(s2)
    s3 = merge_fragments(sort_notes(s2), settings.melodic)
    stages["after_merge_fragments"] = accepted(s3)
    calibrate_velocities(s3, settings.velocity)
    melodic = accepted(s3)
    stages["melodic_rules"] = melodic

    pm = pretty_midi.PrettyMIDI(str(MIDI))
    final = [n for inst in pm.instruments for n in inst.notes]
    stages["final_midi"] = final

    out = {
        "model_notes_raw": len(model),
        "register_flags": sum(1 for n in s2 if n.flags),
        "references": {k: int(v.size) for k, v in refs.items()},
        "stages": {},
    }
    for name, notes in stages.items():
        onsets = uniq([n.start for n in notes])
        row = {"notes": len(notes), "onset_groups": int(onsets.size)}
        for ref_name, ref in refs.items():
            miss = unexplained(ref, onsets)
            row[ref_name] = {"missed": miss, "share": round(miss / ref.size, 3)}
        out["stages"][name] = row

    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path("cache_scratch_loss_stages.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    contextlib.redirect_stdout(sys.stderr)
    raise SystemExit(main())
