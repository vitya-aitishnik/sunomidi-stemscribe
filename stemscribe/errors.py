"""Error hierarchy shared by all pipeline stages."""

from __future__ import annotations


class StemscribeError(Exception):
    """Base class for every error raised by stemscribe itself."""


class UsageError(StemscribeError):
    """Bad input from the user: missing file, unsupported format, bad flag."""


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
