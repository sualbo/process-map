from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from processmap_agent.application.pipeline import analyze
from processmap_agent.domain.models import ProcessInput

SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios"


def _score(result: dict[str, Any]) -> dict[str, Any]:
    # Workshop rubric (lightweight): artifacts + useful opportunities + traceability.
    diagrams = result.get("diagrams", [])
    has_mermaid = any(d.get("type") == "mermaid" and d.get("code") for d in diagrams)
    opps = result.get("automation_opportunities", [])
    validation_ok = result.get("validation_report", {}).get("issues") is not None
    has_trace = bool(result.get("run_trace", {}).get("source_segments"))
    has_backlog_md = bool(result.get("automation_backlog_md"))
    impact_effort_ok = all(
        1 <= o.get("impact", 0) <= 5 and 1 <= o.get("effort", 0) <= 5 and o.get("priority")
        for o in opps
    )
    scoped_count = 5 <= len(opps) <= 10
    critical_questions = [
        q
        for q in result.get("clarifying_questions", [])
        if q.get("critical") or q.get("priority") == "high"
    ]
    return {
        "has_mermaid": has_mermaid,
        "opportunities_count": len(opps),
        "has_validation_report": validation_ok,
        "has_trace": has_trace,
        "has_backlog_md": has_backlog_md,
        "impact_effort_ok": impact_effort_ok,
        "critical_questions": len(critical_questions),
        "pass": bool(
            has_mermaid
            and validation_ok
            and scoped_count
            and impact_effort_ok
            and has_trace
            and has_backlog_md
            and len(critical_questions) >= 3
        ),
    }


def main() -> None:
    scenarios = sorted(SCENARIOS_DIR.glob("*.json"))
    if not scenarios:
        raise SystemExit("No scenarios found.")
    report: list[dict[str, Any]] = []
    for sc in scenarios:
        data = json.loads(sc.read_text(encoding="utf-8"))
        inp = ProcessInput(**data["input"])
        res = analyze(inp).model_dump(mode="json")
        score = _score(res)
        report.append({"scenario": sc.name, "score": score})
    print(json.dumps({"report": report}, ensure_ascii=False, indent=2))
    if not all(
        bool((r.get("score") or {}).get("pass")) for r in report if isinstance(r.get("score"), dict)
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
