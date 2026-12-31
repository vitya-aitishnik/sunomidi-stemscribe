"""Test bootstrap: make the flat-layout package importable without install."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _optional_models_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Набор тестов не зависит от того, что установлено на машине.

    ADTOF — необязательный пакет: при ``engine="auto"`` конвейер берёт модель,
    если она есть. Без этой заглушки тесты проходили бы на одной машине и падали
    на другой, а один тест тянул бы torch. Тест, которому модель нужна, включает
    её сам, подменяя ``adtof_available``.
    """
    from sunomidi_stemscribe import drums_ml

    monkeypatch.setattr(drums_ml, "adtof_available", lambda: False)
