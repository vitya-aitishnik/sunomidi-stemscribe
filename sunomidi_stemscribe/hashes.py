"""Отпечатки аудио: где именно два прогона одной песни разошлись.

Владелец получил на одном и том же файле ``k = 2`` в Windows-сборке и ``k = 3`` на
Linux. Спорить о причине бессмысленно, пока не видно, на какой стадии числа
разъехались: декодер, Demucs, basic-pitch или кластеризация. Поэтому каждая стадия
оставляет короткий ``sha256`` своих сэмплов, а ``meta.json`` собирает их в блок
``hashes``.

Хэшируются сами сэмплы (float32 в памяти), а не файл WAV: заголовки и метаданные
различаются между сборками без единого отличия в звуке.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

#: Параметры «канонического» декодирования: одинаковый поток байт из любого ffmpeg.
CANONICAL_SAMPLE_RATE = 44100
CANONICAL_CHANNELS = 2
CANONICAL_FORMAT = "f32le"


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()[:16]


def pcm_hash(samples: Any, sample_rate: int) -> str:
    """Короткий хэш PCM в памяти: float32, каналы подряд.

    Принимает то, что отдаёт звуковая библиотека (массив или список каналов), и
    приводит к float32 перед хэшированием, чтобы ``float64`` из разных библиотек не
    давал разные отпечатки одного и того же сигнала.
    """
    flat = samples
    try:  # numpy-массив
        flat = samples.astype("float32", copy=False).tobytes()
    except AttributeError:
        if isinstance(samples, (list, tuple)) and samples and not isinstance(samples[0], float):
            parts = []
            for channel in samples:
                try:
                    parts.append(channel.astype("float32", copy=False).tobytes())
                except AttributeError:
                    parts.append(struct.pack(f"<{len(channel)}f", *channel))
            flat = b"".join(parts)
        else:
            flat = struct.pack(f"<{len(samples)}f", *samples)
    return _digest(flat + f"|{sample_rate}".encode())


def ffmpeg_path(settings: Any | None = None) -> str | None:
    """Где взять ffmpeg: рядом с поставкой, потом в ``PATH``."""
    if settings is not None:
        bundle = getattr(settings, "ffmpeg_path", None)
        if bundle and Path(bundle).is_file():
            return str(bundle)
    return shutil.which("ffmpeg")


def canonical_decode_hash(path: Path, settings: Any | None = None) -> dict[str, Any]:
    """Хэш «эталонного» декодирования через ffmpeg с зафиксированными параметрами.

    Один и тот же вызов в exe и в контейнере: моно/стерео, частота и формат сэмпла
    заданы жёстко, без фильтров, без dithering. Если хэши разошлись — расхождение уже
    в декодере, и дальше искать нечего.
    """
    binary = ffmpeg_path(settings)
    if binary is None:
        return {"error": "ffmpeg не найден"}
    command = [
        binary, "-v", "error", "-nostdin", "-i", str(path),
        "-ac", str(CANONICAL_CHANNELS), "-ar", str(CANONICAL_SAMPLE_RATE),
        "-f", CANONICAL_FORMAT, "-",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"ffmpeg не отработал: {exc}"}
    blob = completed.stdout
    frames = len(blob) // (4 * CANONICAL_CHANNELS)
    return {
        "hash": _digest(blob),
        "frames": frames,
        "sample_rate": CANONICAL_SAMPLE_RATE,
        "channels": CANONICAL_CHANNELS,
        "format": CANONICAL_FORMAT,
        "decoder": Path(binary).name,
    }


def wav_pcm_hash(path: Path) -> str | None:
    """Хэш сэмплов готового WAV-стема; ``None``, если файла нет или он не читается."""
    try:
        import soundfile  # noqa: PLC0415 - опционально, нужна только для диагностики

        data, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - диагностика не должна валить прогон
        return None
    return pcm_hash(data.T, int(sample_rate))


def add_meta_hashes(meta_path: Path, **blocks: Any) -> bool:
    """Дописать блоки в ``hashes`` уже записанного ``meta.json`` (диагностика)."""
    import json  # noqa: PLC0415 - только для этой функции

    try:
        payload = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    hashes = payload.setdefault("hashes", {})
    if not isinstance(hashes, dict):
        hashes = {}
        payload["hashes"] = hashes
    hashes.update(blocks)
    Path(meta_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def stems_hashes(stems: Any) -> dict[str, str]:
    """``stem -> hash`` для всех стемов, у которых есть файл."""
    result: dict[str, str] = {}
    for stem in stems:
        path = getattr(stem, "path", None)
        if path is None:
            continue
        digest = wav_pcm_hash(Path(path))
        if digest is not None:
            result[getattr(stem, "name", Path(path).stem)] = digest
    return result
