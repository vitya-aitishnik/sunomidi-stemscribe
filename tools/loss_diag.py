"""Диагностика потерь: audio-active/MIDI-silent и unexplained onsets.

Читает только, ничего не меняет в пайплайне. Считает:
  1. долю времени «стем активен по RMS, нот нет» — для сырых нот basic-pitch
     и для финального MIDI после постобработки;
  2. unexplained audio onsets (±50 мс от ближайшей MIDI-атаки) — для обоих;
  3. пики в сырых onset-активациях модели против аудио-атак;
  4. стерео: корреляция каналов и разница энергии L/R там, где MIDI молчит.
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

STEM = Path("out_track2_two_strict/track2/stems/htdemucs_6s/guitar.wav")
MIDI = Path("out_track2_two_strict/track2/midi/guitar.mid")
HOP = 0.010
ONSET_TOL = 0.050
ACTIVE_DB = -45.0  # порог гейта пустых стемов из пайплайна


def rms_db(y: np.ndarray, sr: int):
    hop = int(round(HOP * sr))
    frames = librosa.util.frame(y, frame_length=hop * 4, hop_length=hop)
    rms = np.sqrt((frames ** 2).mean(axis=0) + 1e-20)
    return 20 * np.log10(rms), np.arange(rms.size) * HOP + (hop * 4 / sr) / 2


def notes_array(notes):
    return np.array([[n.start, n.end] for n in notes], dtype=float).reshape(-1, 2)


def coverage(intervals, times):
    """True для кадров, попавших внутрь хотя бы одной ноты."""
    mask = np.zeros(times.size, dtype=bool)
    for start, end in intervals:
        mask |= (times >= start) & (times < end)
    return mask


def uniq_onsets(times, tol=0.030):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def unexplained(ref_onsets, midi_onsets, tol=ONSET_TOL):
    if midi_onsets.size == 0:
        return ref_onsets.size, 1.0 if ref_onsets.size else 0.0
    d = np.abs(ref_onsets[:, None] - midi_onsets[None, :])
    near = d.min(axis=1) <= tol
    return int((~near).sum()), float((~near).mean()) if ref_onsets.size else 0.0


def main() -> int:
    y, sr = sf.read(STEM, always_2d=True)
    mono = y.mean(axis=1)
    db, times = rms_db(mono, sr)
    active = db > ACTIVE_DB

    # --- сырые ноты и активации модели ---
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    with contextlib.redirect_stdout(sys.stderr):
        model_output, _, raw_events = predict(
            STEM, ICASSP_2022_MODEL_PATH,
            onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=50.0,
        )
    raw = sorted([(float(e[0]), float(e[1]), int(e[2])) for e in raw_events])
    raw_iv = np.array([[s, e] for s, e, _ in raw], dtype=float).reshape(-1, 2)
    raw_on = uniq_onsets([s for s, _, _ in raw])

    # --- финальный MIDI ---
    pm = pretty_midi.PrettyMIDI(str(MIDI))
    fin_notes = [n for inst in pm.instruments for n in inst.notes]
    fin_iv = notes_array(fin_notes)
    fin_on = uniq_onsets([n.start for n in fin_notes])

    # --- аудио-атаки ---
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=int(round(HOP * sr)))
    audio_on = librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=int(round(HOP * sr)),
        backtrack=False, units="time",
    )
    audio_on = uniq_onsets(np.asarray(audio_on))

    # --- onset-активации самой модели ---
    act = np.asarray(model_output["onset"])  # (frames, 88)
    # кадры модели идут с шагом 256/22050 ≈ 11.61 мс
    act_hop = 256.0 / 22050.0
    act_max = act.max(axis=1)
    peaks = librosa.util.peak_pick(
        act_max, pre_max=3, post_max=3, pre_avg=5, post_avg=5,
        delta=0.05, wait=4,
    )
    act_times = np.asarray(peaks) * act_hop
    strong = act_times[act_max[np.asarray(peaks)] >= 0.3]
    strong = uniq_onsets(strong)

    res = {
        "stem": str(STEM),
        "duration_s": round(float(len(mono) / sr), 2),
        "channels": int(y.shape[1]),
    }

    for label, iv, on in (("raw", raw_iv, raw_on), ("final", fin_iv, fin_on)):
        cov = coverage(iv, times)
        act_frames = int(active.sum())
        silent_midi = int((active & ~cov).sum())
        res[label] = {
            "notes": int(iv.shape[0]),
            "active_share": round(float(active.mean()), 3),
            "midi_covers_active": round(float((cov & active).sum() / max(act_frames, 1)), 3),
            "audio_active_midi_silent_s": round(silent_midi * HOP, 2),
            "audio_active_midi_silent_share": round(float(silent_midi / max(act_frames, 1)), 3),
            "audio_onsets": int(audio_on.size),
            "unexplained_onsets": unexplained(audio_on, on)[0],
            "unexplained_share": round(unexplained(audio_on, on)[1], 3),
            "midi_onsets_without_audio": unexplained(on, audio_on)[0],
        }

    res["model_onset_activations"] = {
        "peaks_any": int(act_times.size),
        "peaks_ge_0.3": int(strong.size),
        "unexplained_vs_audio": unexplained(strong, audio_on)[0],
        "audio_onsets_explained_by_activations": round(
            1.0 - unexplained(audio_on, strong)[1], 3
        ),
    }

    # --- стерео ---
    if y.shape[1] == 2:
        L, R = y[:, 0], y[:, 1]
        res["stereo"] = {"channel_corr": round(float(np.corrcoef(L, R)[0, 1]), 3)}
        silent = active & ~coverage(fin_iv, times)
        if silent.any():
            idx = np.flatnonzero(silent)
            l_db, _ = rms_db(L, sr)
            r_db, _ = rms_db(R, sr)
            n = min(idx.size, l_db.size, r_db.size)
            idx = idx[idx < n]
            diff = l_db[idx] - r_db[idx]
            res["stereo"]["lr_diff_db_in_silent"] = round(float(np.mean(diff)), 2)
            res["stereo"]["lr_abs_diff_db_in_silent"] = round(float(np.mean(np.abs(diff))), 2)
    else:
        res["stereo"] = {"mono": True}

    print(json.dumps(res, ensure_ascii=False, indent=2))
    Path("cache_scratch_loss.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
