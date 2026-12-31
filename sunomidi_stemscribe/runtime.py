"""Пути времени выполнения: где лежит приложение, где искать вложенные бинарники и куда писать лог.

В собранном exe (PyInstaller one-dir) рядом с ``sunomidi_stemscribe.exe`` лежит ``ffmpeg.exe``.
torch, demucs и librosa зовут ffmpeg как внешний процесс и ищут его в ``PATH``,
поэтому каталог приложения добавляется в начало ``PATH`` до того, как стартует
любая стадия. В обычной установке из исходников функция ничего не делает:
рядом с пакетом ffmpeg не лежит, и в PATH его должен положить пользователь.

Второе дело этого модуля — объяснить молчаливый запуск. Сборка оконная
(``console=False``), и любой сбой на старте раньше уходил в никуда: окно не
появлялось, консоли нет, следов нет. Теперь старт пишет строку в лог, а
необработанное исключение попадает и в лог, и в окно с сообщением.
"""

from __future__ import annotations

import datetime as _dt
import faulthandler
import os
import sys
import traceback
from pathlib import Path

FFMPEG_NAME = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
LOG_NAME = "sunomidi-stemscribe.log"


def app_dir() -> Path:
    """Return the directory that holds the running application."""
    if getattr(sys, "frozen", False):  # PyInstaller: sys.executable — наш exe
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundled_ffmpeg() -> Path | None:
    """Return the path to a bundled ffmpeg, or ``None`` when it is not shipped."""
    return bundled_file(FFMPEG_NAME)


def bundled_file(name: str) -> Path | None:
    """Find a data file shipped with the build.

    PyInstaller one-dir keeps the exe in the top folder and the collected data
    in ``_internal`` (``sys._MEIPASS``), so both places are checked. From the
    sources there is nothing to find and the caller falls back to its default.
    """
    for folder in (Path(getattr(sys, "_MEIPASS", app_dir())), app_dir()):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def bundled_dir(name: str) -> Path | None:
    """Same search as :func:`bundled_file`, but for a folder."""
    for folder in (Path(getattr(sys, "_MEIPASS", app_dir())), app_dir()):
        candidate = folder / name
        if candidate.is_dir():
            return candidate
    return None


#: папки с весами в поставке
TORCH_HUB_DIR = "torch-hub"
HF_HOME_DIR = "hf-home"


def ensure_model_cache() -> Path | None:
    """Point torch and Hugging Face at the weights shipped in the build.

    demucs 4.1 берёт чекпойнты двумя путями: старые модели через
    ``torch.hub`` (``$TORCH_HOME/hub/checkpoints``), новые — с Hugging Face
    (``$HF_HOME/hub``). Обе папки кладутся в сборку, обе переменные
    выставляются до импорта torch/demucs. Уже заданные пользователем значения
    не перетираются.
    """
    found: Path | None = None

    torch_root = bundled_dir(TORCH_HUB_DIR)
    if torch_root is not None:
        checkpoints = torch_root / "hub" / "checkpoints"
        if checkpoints.is_dir():
            os.environ.setdefault("TORCH_HOME", str(torch_root))
            # Веса уже лежат рядом: пусть demucs не ходит в Hugging Face за тем,
            # что и так есть. Модель, которой в поставке нет, честно скажет об ошибке.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            found = checkpoints

    hf_root = bundled_dir(HF_HOME_DIR)
    if hf_root is not None and (hf_root / "hub").is_dir():
        os.environ.setdefault("HF_HOME", str(hf_root))
        if found is None:
            found = hf_root / "hub"

    return found


def ensure_ffmpeg_on_path() -> Path | None:
    """Put the bundled ffmpeg first in ``PATH`` so every stage finds it.

    Safe to call more than once: the directory is added only if missing, and
    ``FFMPEG_BINARY`` is set only when nothing has set it before.
    """
    ffmpeg = bundled_ffmpeg()
    if ffmpeg is None:
        return None
    folder = str(ffmpeg.parent)
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if folder not in parts:
        os.environ["PATH"] = os.pathsep.join([folder, *parts])
    os.environ.setdefault("FFMPEG_BINARY", str(ffmpeg))
    return ffmpeg


GUI_FLAGS = ("--midi", "--screenshot")


def choose_mode(args: list[str]) -> str:
    """Pick ``"gui"`` or ``"cli"`` for the arguments the exe was started with.

    No arguments means a double click, so the window opens. The window's own
    flags also route there; everything else is a command for the CLI.
    """
    if not args or any(flag in args for flag in GUI_FLAGS):
        return "gui"
    return "cli"


# ---------- лог и сообщение о сбое ----------

def _writable(folder: Path) -> bool:
    """Tell whether we may write files into ``folder``."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write-probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def log_path() -> Path:
    """Pick a log file: next to the exe, else the per-user app data folder."""
    candidates: list[Path] = [app_dir()]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "sunomidi_stemscribe")
    candidates.append(Path.home() / ".sunomidi_stemscribe")
    for folder in candidates:
        if _writable(folder):
            return folder / LOG_NAME
    return Path.home() / LOG_NAME


def log_line(message: str) -> Path:
    """Append one timestamped line to the log and return the log path."""
    path = log_path()
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{stamp}  {message}\n")
    except OSError:
        pass
    return path


def show_error(title: str, text: str) -> None:
    """Show a native message box on Windows, print to stderr elsewhere."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
            return
        except Exception:  # noqa: BLE001 - окно это удобство, не логика
            pass
    print(f"{title}: {text}", file=sys.stderr)


def install_crash_handler() -> Path:
    """Log native faults and unhandled exceptions, and show them to the user."""
    path = log_path()
    try:
        stream = open(path, "a", encoding="utf-8")  # noqa: SIM115 - живёт весь процесс
        faulthandler.enable(stream)
    except OSError:
        pass

    def hook(exc_type, exc, tb):
        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        log_line("НЕОБРАБОТАННАЯ ОШИБКА\n" + detail)
        show_error("sunomidi-stemscribe: ошибка запуска",
                   f"{exc_type.__name__}: {exc}\n\nЛог: {path}")

    sys.excepthook = hook
    return path


class _LogStream:
    """Минимальный поток, который пишет в лог.

    В оконной сборке ``sys.stdout`` и ``sys.stderr`` — это ``None``. Любая
    библиотека, которая печатает прогресс (torch.hub перед скачиванием весов,
    tqdm у demucs), падает на ``None.write`` — и падение выглядит как «модель
    не загрузилась». Подменяем их на этот поток.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def write(self, text: str) -> int:  # noqa: D401 - контракт потока
        if text.strip():
            log_line(f"[вывод] {text.rstrip()}")
        return len(text)

    def flush(self) -> None:
        """Nothing is buffered."""

    def isatty(self) -> bool:
        """tqdm рисует полосу только на терминале; в лог она не нужна."""
        return False


def ensure_streams() -> None:
    """Give the windowed build real stdout/stderr so libraries can print."""
    path = log_path()
    if sys.stdout is None:
        sys.stdout = _LogStream(path)  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _LogStream(path)  # type: ignore[assignment]


__all__ = [
    "FFMPEG_NAME",
    "LOG_NAME",
    "app_dir",
    "bundled_ffmpeg",
    "bundled_file",
    "ensure_ffmpeg_on_path",
    "ensure_model_cache",
    "bundled_dir",
    "ensure_streams",
    "install_crash_handler",
    "log_line",
    "log_path",
    "show_error",
]
