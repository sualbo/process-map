import json
from pathlib import Path

from processmap_agent.application.pipeline import analyze
from processmap_agent.application.runner import _clarifying_questions_md
from processmap_agent.cli_export import main
from processmap_agent.domain.models import ProcessInput


def test_cli_export_creates_artifacts(tmp_path: Path) -> None:
    inp = tmp_path / "input.md"
    inp.write_text(
        "Клиент оставляет заявку -> менеджер готовит КП -> клиент оплачивает", encoding="utf-8"
    )
    out = tmp_path / "out"

    code = main(["--input", str(inp), "--out", str(out), "--process-name", "Smoke Process"])
    assert code == 0

    run_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    expected = [
        "process_spec.md",
        "diagram.mmd",
        "automation_backlog.md",
        "clarifying_questions.md",
        "run_trace.jsonl",
    ]
    for name in expected:
        assert (run_dir / name).exists()

    trace_lines = (run_dir / "run_trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(trace_lines) == 1
    trace = json.loads(trace_lines[0])
    assert isinstance(trace, dict)
    assert "timings_ms" in trace
    assert "id_mapping" in trace
    assert "id_mapping_size" in trace
    for key in [
        "write_process_spec_md",
        "write_diagram_mmd",
        "write_automation_backlog_md",
        "write_clarifying_questions_md",
        "write_trace_jsonl",
    ]:
        assert key in (trace.get("timings_ms") or {})


def test_trace_is_jsonl_or_unique(tmp_path: Path) -> None:
    inp = tmp_path / "input.txt"
    inp.write_text("Шаг1 -> Шаг2 -> Шаг3", encoding="utf-8")
    out = tmp_path / "artifacts"
    code = main(["--input", str(inp), "--out", str(out)])
    assert code == 0
    run_dir = next(p for p in out.iterdir() if p.is_dir())
    trace_path = run_dir / "run_trace.jsonl"
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload.get("mode") == "analyze"


def test_clarifying_questions_md_not_empty() -> None:
    res = analyze(ProcessInput(process_text="Клиент -> Менеджер", desired_formats=["mermaid"]))
    res.clarifying_questions = []
    text = _clarifying_questions_md(res)
    assert "Критичных вопросов не осталось" in text
    assert len(text.strip().splitlines()) >= 2
