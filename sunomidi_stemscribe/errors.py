"""Error hierarchy shared by all pipeline stages."""

from __future__ import annotations


class StemscribeError(Exception):
    """Base class for every error raised by sunomidi_stemscribe itself."""


class UsageError(StemscribeError):
    """Bad input from the user: missing file, unsupported format, bad flag.

    Same shape as :class:`SeparationError`: ``hint`` is the actionable second line
    the CLI prints, e.g. which flag to drop when two of them contradict each other.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        self.hint = hint
        super().__init__(message)


class SeparationError(StemscribeError):
    """The separation stage failed for a reason the user can act on.

    ``hint`` is a second line the CLI prints right after the message: what to
    change, not what went wrong inside demucs.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        self.hint = hint
        super().__init__(message)


class SeparationOutOfMemory(SeparationError):
    """demucs ran out of RAM or VRAM while processing a chunk.

    Kept as its own class so the GUI can offer ``--segment`` as a one-click fix
    instead of showing a raw traceback (M7).
    """


class AnalysisError(StemscribeError):
    """The analysis stage (tempo, grid, key) could not deliver a result.

    Same shape as :class:`SeparationError`: ``hint`` is the actionable second
    line the CLI prints, e.g. which extra to install or whether the file is
    unreadable.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        self.hint = hint
        super().__init__(message)


class TranscriptionError(StemscribeError):
    """The transcription stage could not read a stem or produce notes.

    Same shape as :class:`AnalysisError`: ``hint`` is the actionable second
    line the CLI prints, and a missing heavy dependency is reported here too,
    so the user sees "install the extra", not an ``ImportError`` traceback.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        self.hint = hint
        super().__init__(message)


class ExportError(StemscribeError):
    """The export stage could not write the multitrack file or ``meta.json``.

    Same shape as :class:`AnalysisError`: ``hint`` is the actionable second
    line the CLI prints — which command to run first, or which extra to
    install — rather than a traceback from pretty_midi or mido.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        self.hint = hint
        super().__init__(message)


class NotImplementedStep(StemscribeError):
    """A pipeline stage exists as a placeholder only.

    Raised by the M0 stubs so that the CLI, the tests and the GUI can show a
    precise "not implemented yet" message instead of crashing with an import
    error or silently producing an empty result.
    """

    def __init__(self, stage: str, milestone: str = "") -> None:
        self.stage = stage
        self.milestone = milestone
        message = f"stage {stage!r} is not implemented yet"
        if milestone:
            message += f" (planned for {milestone})"
        super().__init__(message)
