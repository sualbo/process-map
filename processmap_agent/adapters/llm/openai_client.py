from __future__ import annotations

import json
from typing import Any, cast

import httpx

from processmap_agent.adapters.llm.base import LLMClient, ProcessExtractionRequest

PROCESS_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "process_name": {"type": "string"},
        "roles": {"type": "array", "items": {"type": "string"}},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "key": {"type": "string"},
                    "type": {"type": "string", "enum": ["start", "task", "gateway", "end"]},
                    "label": {"type": "string"},
                    "role": {"type": ["string", "null"]},
                    "source_segments": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["key", "type", "label"],
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "condition": {"type": ["string", "null"]},
                    "source_segments": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["source", "target", "condition"],
            },
        },
        "exceptions": {"type": "array", "items": {"type": "string"}},
        "rules": {"type": "array", "items": {"type": "string"}},
        "sla": {"type": "array", "items": {"type": "string"}},
        "inputs": {"type": "array", "items": {"type": "string"}},
        "outputs": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "process_name",
        "roles",
        "nodes",
        "edges",
        "exceptions",
        "rules",
        "sla",
        "inputs",
        "outputs",
        "assumptions",
    ],
}


class OpenAIResponsesClient(LLMClient):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _prompt(self, req: ProcessExtractionRequest) -> str:
        seg_lines = [f"{s['id']}: {s['text']}" for s in req.segments]
        answers = req.user_answers_text or ""
        roles_hint = ", ".join(req.roles_hint or [])
        return (
            "Задача: извлечь структуру процесса из исходного текста.\n"
            "ВАЖНО:\n"
            "- base_process_text — единственный источник шагов процесса.\n"
            "- user_answers_text — это уточнения/метаданные, не превращай их в шаги.\n"
            "- Не добавляй шаги-инструкции вида 'сделай/убери/перегенерируй'.\n"
            "- Условия оформляй gateway с минимум 2 исходами и осмысленными condition.\n"
            "- SLA/правила/регламенты выноси в sla/rules/inputs/outputs/exceptions, а не в steps.\n"
            "- Если ответы пользователя уточняют исходы для уже существующего условия, убери заглушки и верни реальные исходы.\n"
            "- Новые шаги допустимы только если они явно следуют из ответов как уточнение существующего места процесса.\n\n"
            f"base_process_text:\n{req.base_process_text}\n\n"
            f"user_answers_text:\n{answers}\n\n"
            f"roles_hint: {roles_hint}\n"
            f"sla_hours_hint: {req.sla_hours}\n\n"
            "segments (use source_segments like S001):\n" + "\n".join(seg_lines)
        )

    def extract_process_json(self, req: ProcessExtractionRequest) -> dict[str, Any]:
        url = f"{self.base_url}/responses"
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Return only valid JSON matching the provided schema.",
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": self._prompt(req)}],
                },
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "process_extraction",
                    "strict": True,
                    "schema": PROCESS_EXTRACTION_SCHEMA,
                }
            },
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = cast(dict[str, Any], resp.json())
        text = _extract_text_from_responses(data)
        return cast(dict[str, Any], json.loads(text))


def _extract_text_from_responses(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return cast(str, data["output_text"])
    output = data.get("output", [])
    parts: list[str] = []
    if isinstance(output, list):
        for item in output:
            content = item.get("content", []) if isinstance(item, dict) else []
            if not isinstance(content, list):
                continue
            for c in content:
                if not isinstance(c, dict):
                    continue
                if isinstance(c.get("text"), str):
                    parts.append(c["text"])
    joined = "".join(parts).strip()
    if joined:
        return joined
    raise ValueError("OpenAI Responses API returned no parseable text content")
