"""Stage 5 — MIDI and ``meta.json`` export (M6).

Writes one multitrack ``song.mid`` (GM programs, one track per stem, optional
metronome track) plus optional per-stem ``.mid`` files, and the sidecar
``meta.json`` with tempo, grid, key and per-note confidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .config import APP_NAME, APP_VERSION, MIDI_TICKS_PER_BEAT, Settings
from .errors import NotImplementedStep
from .rhythm import AnalysisResult
from .transcription import NoteEvent

#: General MIDI program per stem; drum tracks always use channel 9.
GM_PROGRAMS: Final[dict[str, int]] = {
    "drums": 0,      # channel 9, program ignored
    "kick": 0,
    "snare": 0,
    "toms": 0,
    "hihat": 0,
    "cymbals": 0,
    "bass": 33,      # electric bass (finger)
    "other": 25,     # acoustic guitar (steel)
    "vocals": 54,    # synth voice
    "lead": 81,      # lead 1 (square)
    "piano": 0,      # acoustic grand
}

DRUM_CHANNEL: Final[int] = 9


@dataclass(slots=True)
class ExportResult:
    """Files written for one song."""

    song: Path
    midi_files: list[Path] = field(default_factory=list)
    meta_path: Path | None = None
    #: per-stem note counts, handy for the CLI summary.
    note_counts: dict[str, int] = field(default_factory=dict)


def export_song(
    song: Path,
    analysis: AnalysisResult,
    notes: list[NoteEvent],
    settings: Settings,
    *,
    per_stem_files: bool = True,
) -> ExportResult:
    """Write ``song.mid`` (+ per-stem MIDIs) and ``meta.json``.

    TODO(M6): build the multitrack file with pretty_midi, set tempo and time
    signature from ``analysis``, one track per stem with :data:`GM_PROGRAMS`,
    encode confidence as CC11, and write the sidecar described in
    :func:`write_meta`.
    """
    raise NotImplementedStep("MIDI export", "M6")


def write_meta(
    path: Path,
    *,
    song: Path,
    analysis: AnalysisResult,
    notes: list[NoteEvent],
    settings: Settings,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the ``meta.json`` sidecar and return its path.

    TODO(M6): fill in the payload — ``bpm``, ``beats``, ``downbeats``,
    ``time_signature``, ``key``, ``modulations``, ``duration``, per-stem note
    counts and the rejected notes with their reasons.
    """
    raise NotImplementedStep("meta.json export", "M6")


def meta_payload(
    *,
    song: Path,
    analysis: AnalysisResult,
    notes: list[NoteEvent],
    settings: Settings,
) -> dict[str, Any]:
    """Build the ``meta.json`` dictionary without touching the disk.

    Pure and side-effect free, so the GUI can preview it and tests can compare
    it; serialisation happens in :func:`write_meta`.
    """
    accepted = [note for note in notes if not note.rejected]
    rejected = [note for note in notes if note.rejected]
    return {
        "app": {"name": APP_NAME, "version": APP_VERSION},
        "source": {"file": Path(song).name, "duration": analysis.duration},
        "tempo": {
            "bpm": round(analysis.bpm, 3),
            "time_signature": list(analysis.time_signature),
            "ticks_per_beat": MIDI_TICKS_PER_BEAT,
            "beats": [round(t, 4) for t in analysis.beats],
            "downbeats": [round(t, 4) for t in analysis.downbeats],
        },
        "key": {
            "tonic": analysis.key.tonic,
            "mode": analysis.key.mode,
            "confidence": round(analysis.key.confidence, 4),
            "modulations": [
                {"time": round(time, 4), "tonic": key.tonic, "mode": key.mode}
                for time, key in analysis.modulations
            ],
        },
        "models": {
            "separator": settings.models.separator,
            "rhythm": settings.models.rhythm_analyzer,
            "mono": settings.models.mono_transcriber,
            "poly": settings.models.poly_transcriber,
        },
        "notes": {
            "total": len(notes),
            "accepted": len(accepted),
            "rejected": [
                {"pitch": note.pitch, "start": round(note.start, 4),
                 "stem": note.stem, "reason": note.reject_reason}
                for note in rejected
            ],
        },
        "settings": {
            "device": settings.device,
            "sample_rate": settings.sample_rate,
            "jobs": settings.jobs,
            "velocity": {
                "min": settings.velocity.min_velocity,
                "max": settings.velocity.max_velocity,
                "percentiles": [settings.velocity.low_percentile,
                                settings.velocity.high_percentile],
            },
        },
    }


def dumps_meta(payload: dict[str, Any]) -> str:
    """Serialise a meta payload as UTF-8 JSON with stable formatting."""
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
