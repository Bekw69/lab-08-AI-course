"""Domain exceptions for shoplearn.

All subclasses of ``ShoplearnError`` are caught at the CLI boundary and printed as short,
human-readable messages on stderr without a Python traceback.
"""

from __future__ import annotations


class ShoplearnError(Exception):
    """Base error for expected user-facing failures in shoplearn."""


class ValidationError(ShoplearnError):
    """Raised when CLI or API arguments are missing or outside allowed ranges."""


class CheckpointError(ShoplearnError):
    """Raised when a checkpoint file cannot be read, written, or fails validation."""


class ResumeMismatchError(ShoplearnError):
    """Raised when --resume arguments disagree with settings stored in the checkpoint."""
