"""Вендоренная копия ADTOF: пакет импортируется, веса на месте, движок его выбирает.

Заглушка из ``conftest`` намеренно отключает ADTOF для всего набора, поэтому
логику выбора движка проверяем с явно включённой моделью, а настоящий импорт —
напрямую, без обхода ``drum_engine``.
"""
from __future__ import annotations

from pathlib import Path


def test_vendored_package_imports() -> None:
    import adtof_pytorch

    assert Path(adtof_pytorch.__file__).parent.name == "adtof_pytorch"


def test_weights_are_present() -> None:
    import adtof_pytorch

    data = Path(adtof_pytorch.__file__).parent / "data"
    files = list(data.glob("*.pth"))
    assert files, f"в {data} нет весов"
    assert files[0].stat().st_size > 1024 * 1024  # веса, а не заглушка


def test_drum_engine_picks_adtof_when_available(monkeypatch) -> None:
    from sunomidi_stemscribe import drums_ml
    from sunomidi_stemscribe.config import Settings
    from sunomidi_stemscribe.transcription import drum_engine

    monkeypatch.setattr(drums_ml, "adtof_available", lambda: True)
    assert drum_engine(Settings()) == "adtof"


def test_drum_engine_falls_back_to_rules(monkeypatch) -> None:
    from sunomidi_stemscribe import drums_ml
    from sunomidi_stemscribe.config import Settings
    from sunomidi_stemscribe.transcription import drum_engine

    monkeypatch.setattr(drums_ml, "adtof_available", lambda: False)
    assert drum_engine(Settings()) == "classic"


def test_named_engine_wins_over_availability(monkeypatch) -> None:
    """Если владелец явно назвал движок, наличие пакета уже не спрашивают."""
    from sunomidi_stemscribe import drums_ml
    from sunomidi_stemscribe.config import Settings
    from sunomidi_stemscribe.transcription import drum_engine

    monkeypatch.setattr(drums_ml, "adtof_available", lambda: False)
    settings = Settings()
    object.__setattr__(settings.drums, "engine", "adtof")
    assert drum_engine(settings) == "adtof"
