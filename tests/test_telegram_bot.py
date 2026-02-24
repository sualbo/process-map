from typing import Any

from processmap_agent.application.pipeline import analyze
from processmap_agent.domain.models import AnalysisResult, ProcessInput, ValidationIssue
from processmap_agent.telegram.bot import (
    _looks_like_new_process,
    _new_session,
    _process_session_text,
    _render_reply,
)


def _sample_result(text: str) -> AnalysisResult:
    return analyze(ProcessInput(process_text=text, desired_formats=["mermaid"]))


def test_looks_like_new_process_treats_q_answers_as_answers() -> None:
    answers = (
        "Q2: Роли — Клиент, Менеджер, Бухгалтерия\n"
        "Q3: SLA 4 часа\n"
        "Q4: Источник истины — CRM\n"
        "Q5: Исключения — нет оплаты, нет документов"
    )
    assert _looks_like_new_process(answers) is False
    assert _looks_like_new_process("Шаг1 → Шаг2 → Шаг3") is True


def test_looks_like_new_process_classifies_answers_false() -> None:
    text = "Роли: Клиент, Менеджер\nУсловия: да/нет\nSLA: 4 часа\nИсточник истины: CRM"
    assert _looks_like_new_process(text) is False


def test_session_flow() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_analyze(inp: ProcessInput) -> AnalysisResult:
        calls.append(("analyze", {"process_text": inp.process_text}))
        return _sample_result(inp.process_text)

    def fake_refine(**kwargs: Any) -> AnalysisResult:
        calls.append(("refine", kwargs))
        return _sample_result(kwargs["base_text"])

    session = _new_session()
    base_text = "Клиент оставляет заявку -> оператор проверяет -> менеджер отправляет КП"
    session, _res1, mode1 = _process_session_text(
        session, base_text, analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    assert mode1 == "analyze"
    assert session["state"] == "WAITING_ANSWERS"
    assert session["base_process_text"] == base_text

    answers = "Q2: Роли — Клиент, Оператор, Менеджер\nQ3: SLA 4 часа\nQ4: Источник истины — CRM"
    session, _res2, mode2 = _process_session_text(
        session, answers, analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    assert mode2 == "refine"
    assert session["state"] in {"WAITING_ANSWERS", "DONE"}
    assert "Q2:" in str(session["accumulated_answers_text"])
    assert calls[-1][0] == "refine"
    assert calls[-1][1]["base_text"] == base_text
    assert "Q3: SLA 4 часа" in calls[-1][1]["answers_text"]

    new_base = "Лид -> звонок -> КП -> договор -> счет -> оплата"
    session, _res3, mode3 = _process_session_text(
        session, new_base, analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    assert mode3 == "reset_analyze"
    assert session["state"] == "WAITING_ANSWERS"
    assert session["base_process_text"] == new_base


def test_session_refine_uses_base_not_answers() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_analyze(inp: ProcessInput) -> AnalysisResult:
        calls.append(("analyze", {"process_text": inp.process_text}))
        return _sample_result(inp.process_text)

    def fake_refine(**kwargs: Any) -> AnalysisResult:
        calls.append(("refine", kwargs))
        return _sample_result(kwargs["base_text"])

    session = _new_session()
    base = "Клиент оставляет заявку → Оператор проверяет → Менеджер готовит КП → Клиент подписывает акт"
    session, _res1, _ = _process_session_text(
        session, base, analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    answers = (
        "Роли и кто что делает: Клиент, Оператор, Менеджер. SLA: 4 часа. Источник истины: CRM."
    )
    session, _res2, mode = _process_session_text(
        session, answers, analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    assert mode == "refine"
    assert calls[-1][0] == "refine"
    assert calls[-1][1]["base_text"] == base
    assert "Роли и кто что делает" in calls[-1][1]["answers_text"]
    assert session["base_process_text"] == base


def test_single_pipeline_run_per_message() -> None:
    calls: list[str] = []

    def fake_analyze(inp: ProcessInput) -> AnalysisResult:
        calls.append("analyze")
        return _sample_result(inp.process_text)

    def fake_refine(**kwargs: Any) -> AnalysisResult:
        calls.append("refine")
        return _sample_result(kwargs["base_text"])

    session = _new_session()
    _process_session_text(
        session, "Лид -> звонок -> КП", analyze_fn=fake_analyze, refine_fn=fake_refine
    )
    assert calls == ["analyze"]

    calls.clear()
    waiting = _new_session()
    waiting["state"] = "WAITING_ANSWERS"
    waiting["base_process_text"] = "Лид -> звонок -> КП"
    _process_session_text(
        waiting,
        "Q2: Роли — Менеджер\nQ3: SLA 4 часа",
        analyze_fn=fake_analyze,
        refine_fn=fake_refine,
    )
    assert calls == ["refine"]


def test_reply_shows_warnings_when_no_questions_but_critical_issues() -> None:
    res = _sample_result("Клиент -> Менеджер")
    res.clarifying_questions = []
    res.validation_report.issues = [
        ValidationIssue(
            severity="error",
            code="DUP_GATE_COND",
            message="Gateway has duplicate outgoing conditions",
        )
    ]
    text = _render_reply(res)
    assert "Ошибки схемы" in text
    assert "Критичных вопросов не осталось" not in text
