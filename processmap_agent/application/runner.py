from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from processmap_agent.application.pipeline import analyze
from processmap_agent.domain.models import AnalysisResult, MermaidDiagram, ProcessInput


@dataclass(frozen=True)
class ExportResult:
    run_id: str
    run_dir: Path
    files: dict[str, Path]


TRACE_FILE_NAME = "run_trace.jsonl"
EXPORT_FILE_NAMES = [
    "process_spec.md",
    "diagram.mmd",
    "automation_backlog.md",
    "clarifying_questions.md",
    TRACE_FILE_NAME,
]


def generate_run_id() -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{ts}-{uuid.uuid4().hex[:8]}"


def _pick_mermaid(result: AnalysisResult) -> str:
    for d in result.diagrams:
        if isinstance(d, MermaidDiagram):
            return d.code
    return ""


def _clarifying_questions_md(result: AnalysisResult) -> str:
    lines = ["# Clarifying Questions", ""]
    if result.clarifying_questions:
        for idx, q in enumerate(result.clarifying_questions, start=1):
            critical = " [CRITICAL]" if q.critical else ""
            rationale = f" — {q.rationale}" if q.rationale else ""
            lines.append(f"{idx}. ({q.priority}){critical} {q.question}{rationale}")
    else:
        lines.append("• Критичных вопросов не осталось.")

    critical_issues = [
        x
        for x in (result.run_trace.get("validation_issues") or [])
        if isinstance(x, dict) and x.get("severity") == "error"
    ]
    if critical_issues:
        lines.extend(["", "## Ошибки схемы (нужна правка)"])
        for issue in critical_issues[:5]:
            lines.append(f"• [{issue.get('code', 'ERR')}] {issue.get('message', '')}")
    return "\n".join(lines).strip() + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_export_file_contents(result: AnalysisResult) -> tuple[dict[str, str], dict[str, Any]]:
    text_files = {
        "process_spec.md": result.process_spec_md,
        "diagram.mmd": _pick_mermaid(result),
        "automation_backlog.md": result.automation_backlog_md,
        "clarifying_questions.md": _clarifying_questions_md(result),
    }
    return text_files, result.run_trace


def export_from_file_contents(
    *,
    text_files: dict[str, str],
    run_trace: dict[str, Any],
    out_dir: str = ".data/artifacts",
    run_id: str | None = None,
) -> ExportResult:
    export_run_id = run_id or generate_run_id()
    run_dir = Path(out_dir) / export_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "process_spec.md": run_dir / "process_spec.md",
        "diagram.mmd": run_dir / "diagram.mmd",
        "automation_backlog.md": run_dir / "automation_backlog.md",
        "clarifying_questions.md": run_dir / "clarifying_questions.md",
        TRACE_FILE_NAME: run_dir / TRACE_FILE_NAME,
    }
    trace_payload = dict(run_trace)
    timings_ms = dict(trace_payload.get("timings_ms") or {})
    file_timing_keys = {
        "process_spec.md": "write_process_spec_md",
        "diagram.mmd": "write_diagram_mmd",
        "automation_backlog.md": "write_automation_backlog_md",
        "clarifying_questions.md": "write_clarifying_questions_md",
    }
    for name, path in files.items():
        if name == TRACE_FILE_NAME:
            continue
        start = time.perf_counter()
        _atomic_write_text(path, text_files.get(name, ""))
        timings_ms[file_timing_keys[name]] = int((time.perf_counter() - start) * 1000)

    trace_payload["timings_ms"] = timings_ms
    trace_payload["timings_ms"] = dict(timings_ms)
    trace_payload["timings_ms"]["write_trace_jsonl"] = 0
    trace_payload["timings_ms"]["write_backlog_md"] = trace_payload["timings_ms"].get(
        "write_automation_backlog_md", 0
    )
    trace_payload["timings_ms"]["write_questions_md"] = trace_payload["timings_ms"].get(
        "write_clarifying_questions_md", 0
    )
    trace_text = json.dumps(trace_payload, ensure_ascii=False) + "\n"
    trace_start = time.perf_counter()
    _atomic_write_text(files[TRACE_FILE_NAME], trace_text)
    trace_payload["timings_ms"]["write_trace_jsonl"] = int(
        (time.perf_counter() - trace_start) * 1000
    )
    # Persist the measured trace-write timing in the exported file.
    trace_text = json.dumps(trace_payload, ensure_ascii=False) + "\n"
    _atomic_write_text(files[TRACE_FILE_NAME], trace_text)
    return ExportResult(run_id=export_run_id, run_dir=run_dir, files=files)


def export_analysis_result(
    *,
    result: AnalysisResult,
    out_dir: str = ".data/artifacts",
    run_id: str | None = None,
) -> ExportResult:
    text_files, trace = build_export_file_contents(result)
    return export_from_file_contents(
        text_files=text_files, run_trace=trace, out_dir=out_dir, run_id=run_id
    )


def run_export(
    *,
    process_text: str,
    process_name: str | None = None,
    goal: str | None = None,
    out_dir: str = ".data/artifacts",
) -> ExportResult:
    inp = ProcessInput(
        process_text=process_text,
        process_name=process_name,
        goal=goal,
        desired_formats=["mermaid", "bpmn_io"],
    )
    result = analyze(inp)

    return export_analysis_result(result=result, out_dir=out_dir)
