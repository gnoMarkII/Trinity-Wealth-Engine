"""Stable application-level errors for multi-app write clients."""
from __future__ import annotations


class KnowledgeWriteError(RuntimeError):
    """Base error for command submission and receipt handling."""


class WriteCommandValidationError(KnowledgeWriteError):
    """The command is invalid and must not be retried automatically."""


class WriteUnavailableError(KnowledgeWriteError):
    """The broker is unavailable; retry may be safe using the same command."""
