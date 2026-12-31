"""Бас не склеивает повтор одной ноты: это ритм, а не дубль."""

from __future__ import annotations

from sunomidi_stemscribe.config import STEM_POLICY_FIELDS, Settings
from sunomidi_stemscribe.humanize import humanize
from sunomidi_stemscribe.transcription import NoteEvent


def _note(start: float, end: float, velocity: int = 90) -> NoteEvent:
    return NoteEvent(pitch=45, start=start, end=end, velocity=velocity, stem="bass")


def _analysis():
    from sunomidi_stemscribe.rhythm import AnalysisResult, KeyEstimate

    return AnalysisResult(
        bpm=120.0,
        beats=tuple(i * 0.5 for i in range(48)),
        downbeats=tuple(i * 2.0 for i in range(12)),
        key=KeyEstimate(tonic="C", mode="major", confidence=0.9),
        duration=24.0,
    )


def test_bass_policy_switches_the_merge_off() -> None:
    settings = Settings()

    assert settings.stem_policies.policies["bass"].merge_same_pitch is False
    assert "merge_same_pitch" in STEM_POLICY_FIELDS
    resolved = settings.stem_policies.resolve("bass", settings.humanize)
    assert resolved.settings.merge_same_pitch is False


def test_two_attacks_on_one_pitch_survive_on_the_bass() -> None:
    settings = Settings()
    notes = [_note(1.0, 1.2, 80), _note(1.26, 1.46, 95)]

    humanize(notes, bpm=120.0, analysis=_analysis(), settings=settings)

    alive = [note for note in notes if not note.rejected]
    assert len(alive) == 2


def test_other_still_merges_the_same_pair() -> None:
    settings = Settings()
    notes = [
        NoteEvent(pitch=45, start=1.0, end=1.2, velocity=80, stem="other"),
        NoteEvent(pitch=45, start=1.23, end=1.45, velocity=95, stem="other"),
    ]

    humanize(notes, bpm=120.0, analysis=_analysis(), settings=settings)

    alive = [note for note in notes if not note.rejected]
    assert len(alive) == 1
