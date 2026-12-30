"""Сколько нот вне лада в готовых дорожках и какие они по длине."""

from __future__ import annotations

import json
from pathlib import Path

import pretty_midi

MIDI_DIR = Path("out_t5_full/track5/midi")
META = Path("out_t5_full/track5/meta.json")

#: Полутоны от тоники для натурального и гармонического минора.
NATURAL_MINOR = {0, 2, 3, 5, 7, 8, 10}
HARMONIC_MINOR = {0, 2, 3, 5, 7, 8, 11}
MAJOR = {0, 2, 4, 5, 7, 9, 11}

TONICS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6,
          "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def scale_of(tonic: str, mode: str) -> set[int]:
    base = TONICS.get(tonic, 0)
    steps = NATURAL_MINOR if mode == "minor" else MAJOR
    return {(base + step) % 12 for step in steps}


def main() -> int:
    meta = json.loads(META.read_text())
    key = meta["key"]
    natural = scale_of(key["tonic"], key["mode"])
    harmonic = scale_of(key["tonic"], "minor" if key["mode"] == "minor" else "major")
    harmonic = {(t + 11) % 12 for t in scale_of(key["tonic"], key["mode"])} | natural

    rows = []
    for path in sorted(MIDI_DIR.glob("*.mid")):
        if path.name.endswith(".candidates.mid") or path.name == "track5.mid":
            continue
        midi = pretty_midi.PrettyMIDI(str(path))
        notes = [n for inst in midi.instruments for n in inst.notes]
        if not notes:
            continue
        out_nat = [n for n in notes if n.pitch % 12 not in natural]
        out_harm = [n for n in notes if n.pitch % 12 not in harmonic]
        short_out = [n for n in out_nat if (n.end - n.start) < 0.12]
        long_out = [n for n in out_nat if (n.end - n.start) >= 0.12]
        rows.append({
            "stem": path.stem,
            "notes": len(notes),
            "out_of_natural": len(out_nat),
            "share_natural": round(len(out_nat) / len(notes), 3),
            "out_of_harmonic": len(out_harm),
            "out_short_under_120ms": len(short_out),
            "out_long": len(long_out),
            "out_long_pitches": sorted({pretty_midi.note_number_to_name(n.pitch) for n in long_out})[:12],
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    print(json.dumps({"key": key, "natural_scale": sorted(natural), "harmonic": sorted(harmonic)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
