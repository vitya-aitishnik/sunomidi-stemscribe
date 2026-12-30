"""Карточка стема: сколько ударов слышно, сколько доехало до MIDI.

Сравнивает три вещи на одном стеме:
  - аудио-атаки (эталон, librosa onset detection);
  - ноты, которые выдала модель с текущими порогами (0.5 / 0.3);
  - ноты в доставленном MIDI;
  - кандидатный проход с низким порогом (0.3 / 0.2) — верхняя граница.

Запуск:
    python tools/attack_check.py out_t4/track4/stems/htdemucs_ft/other.wav \
        out_t4/track4/midi/other.mid
Пайплайн не меняет, только читает и меряет.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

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


def row(name, ref, notes_or_starts, count_notes=None):
    starts = uniq(notes_or_starts)
    m = missed(ref, starts)
    return {
        "stage": name,
        "notes": count_notes,
        "attack_groups": int(starts.size),
        "missed": m,
        "missed_share": round(m / ref.size, 3) if ref.size else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stem", type=Path)
    parser.add_argument("midi", type=Path, nargs="+")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    y, sr = sf.read(args.stem, always_2d=True)
    mono = y.mean(axis=1)
    hop = int(round(HOP * sr))
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    ref = uniq(np.asarray(librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=hop, units="time")))

    delivered = []
    for path in args.midi:
        pm = pretty_midi.PrettyMIDI(str(path))
        delivered.extend(n.start for inst in pm.instruments for n in inst.notes)
    delivered_count = len(delivered)

    rows = [row("доставленный MIDI", ref, delivered, delivered_count)]
    for label, onset_thr, frame_thr, min_ms in (
        ("модель 0.5/0.3 (текущая)", 0.5, 0.3, 50.0),
        ("кандидатный проход 0.3/0.2", 0.3, 0.2, 30.0),
    ):
        with contextlib.redirect_stdout(sys.stderr):
            _, _, events = predict(args.stem, ICASSP_2022_MODEL_PATH,
                                   onset_threshold=onset_thr,
                                   frame_threshold=frame_thr,
                                   minimum_note_length=min_ms)
        rows.append(row(label, ref, [float(e[0]) for e in events], len(events)))

    out = {
        "stem": str(args.stem),
        "midi": [str(p) for p in args.midi],
        "duration_s": round(len(mono) / sr, 2),
        "audio_attacks": int(ref.size),
        "rows": rows,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
