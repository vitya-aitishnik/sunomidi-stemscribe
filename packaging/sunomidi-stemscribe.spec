# -*- mode: python ; coding: utf-8 -*-
"""Сборка sunomidi-stemscribe.exe: окно PySide6 и CLI в одном каталоге.

Почему spec, а не «pyinstaller -F main.py»: приложение тянет torch, demucs,
librosa и Qt, и половина модулей подключается лениво — PyInstaller о них не
догадается. Здесь они перечислены явно; то же самое дублируется в
`.github/workflows/windows-exe.yml`, который и запускает эту сборку.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH задаёт PyInstaller

datas, binaries, hiddenimports = [], [], []

for package in ("demucs", "librosa", "torch", "torchaudio", "soundfile", "onnxruntime",
                "basic_pitch", "beat_this", "pretty_midi", "mido", "adtof_pytorch"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    except Exception:  # пакета может не быть (ADTOF необязателен)
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

hiddenimports += collect_submodules("sunomidi_stemscribe")
hiddenimports += ["PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"]

# Веса ADTOF лежат внутри вендоренного пакета adtof_pytorch (папка data).
adtof_weights = ROOT / "adtof_pytorch" / "data"
if adtof_weights.is_dir():
    datas.append((str(adtof_weights), "adtof_pytorch/data"))

# Логотип и иконка: gui/theme.py ищет их рядом с собой (assets/), поэтому кладём
# по тому же относительному пути; icon.ico идёт и в ресурсы самого exe.
gui_assets = ROOT / "sunomidi_stemscribe" / "gui" / "assets"
if gui_assets.is_dir():
    datas.append((str(gui_assets), "sunomidi_stemscribe/gui/assets"))
APP_ICON = str(gui_assets / "icon.ico") if (gui_assets / "icon.ico").is_file() else None

# Веса beat_this: качаются в workflow перед сборкой. Без них первый запуск
# лезет на сервер JKU, и при недоступной сети анализ падает.
rhythm_weights = ROOT / "packaging" / "beat_this-final0.ckpt"
if rhythm_weights.is_file():
    datas.append((str(rhythm_weights), "."))

# Веса demucs (все три модели) — тоже в поставку: TORCH_HOME и HF_HOME
# выставляются на эти папки при старте, и первый запуск не ходит в сеть.
demucs_cache = ROOT / "packaging" / "torch-hub"
if demucs_cache.is_dir():
    datas.append((str(demucs_cache), "torch-hub"))

hf_cache = ROOT / "packaging" / "hf-home"
if hf_cache.is_dir():
    datas.append((str(hf_cache), "hf-home"))

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "PyQt5", "PyQt6"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sunomidi-stemscribe",
    console=False,
    icon=APP_ICON,
)

# Второй exe — тот же код, но с консолью: по нему видно, что происходит,
# когда оконная сборка молчит. Запуск: sunomidi_stemscribe-cli.exe run song.mp3
exe_cli = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sunomidi-stemscribe-cli",
    console=True,
    icon=APP_ICON,
)

coll = COLLECT(exe, exe_cli, a.binaries, a.datas, name="sunomidi-stemscribe")
