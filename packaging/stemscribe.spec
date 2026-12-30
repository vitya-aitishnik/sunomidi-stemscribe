# -*- mode: python ; coding: utf-8 -*-
"""Сборка stemscribe.exe: окно PySide6 и CLI в одном каталоге.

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
                "basic_pitch", "beat_this", "pretty_midi", "mido"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    except Exception:  # пакета может не быть (ADTOF необязателен)
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

hiddenimports += collect_submodules("stemscribe")
hiddenimports += ["PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"]

# Веса ADTOF лежат в соседнем репозитории (необязательная зависимость).
adtof_weights = Path("/opt/data/projects/adtof/src/adtof_pytorch/data")
if adtof_weights.is_dir():
    datas.append((str(adtof_weights), "adtof_pytorch/data"))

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
    name="stemscribe",
    console=False,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="stemscribe")
