from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ProcessExtractionRequest:
    base_process_text: str
    segments: list[dict[str, str]]
    user_answers_text: str | None = None
    roles_hint: list[str] | None = None
    sla_hours: int | None = None


class LLMClient(Protocol):
    def extract_process_json(self, req: ProcessExtractionRequest) -> dict[str, Any]: ...
