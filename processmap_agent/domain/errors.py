from __future__ import annotations


class ProcessMapError(Exception):
    """Base error."""


class ValidationError(ProcessMapError):
    """Raised when validation fails."""


class StorageError(ProcessMapError):
    """Raised by storage adapter."""


class LLMError(ProcessMapError):
    """Raised by LLM adapter."""
