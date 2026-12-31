"""sunomidi_stemscribe — turn a mixed song into per-stem MIDI with honest velocity.

The package core is dependency free: heavy stacks (torch, demucs, librosa)
are imported lazily inside stage functions so that ``sunomidi_stemscribe --help``
works on a bare Python interpreter.
"""

from __future__ import annotations

from .config import APP_NAME, APP_VERSION

__version__ = APP_VERSION

__all__ = ["APP_NAME", "__version__"]
