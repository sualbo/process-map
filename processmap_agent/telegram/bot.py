from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Callable
from typing import Any, Literal

from telegram import Update
from telegram.error import NetworkError, RetryAfter, TimedOut
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from processmap_agent.adapters.storage.sqlite import SQLiteStorage
from processmap_agent.application.pipeline import analyze, analyze_refined
from processmap_agent.application.runner import (
    EXPORT_FILE_NAMES,
    TRACE_FILE_NAME,
    build_export_file_contents,
    export_analysis_result,
    export_from_file_contents,
)
from processmap_agent.config import settings
from processmap_agent.domain.models import AnalysisResult, MermaidDiagram, ProcessInput

storage = SQLiteStorage(settings.sqlite_path)
logger = logging.getLogger(__name__)
_ANSWER_MARKER_RE = re.compile(
    r"\b(q\d+|роли|условия|sla|источник истины|правила|исключения|входные данные|входы|выходы|inputs|outputs)\b",
    re.I,
)
_ARROW_TOKEN_RE = re.compile(r"(->|→|⇒|➜)")
_STEP_LINE_RE = re.compile(r"^\s*(?:[-•]\s*)?(?:[А-ЯA-Z][а-яa-z]+|\d+[.)])\s+.{3,}$")


def _allowed_chat(update: Update) -> bool:
    allow = settings.telegram_allowed_chat_ids
    if not allow:
        return True
    try:
        allowed = {int(x.strip()) for x in allow.split(",") if x.strip()}
    except ValueError:
        return True
    chat_id = update.effective_chat.id if update.effective_chat else None
    return chat_id in allowed if chat_id is not None else False


def _chat_key(update: Update) -> str | None:
    if not update.effective_chat:
        return None
    return str(update.effective_chat.id)


def _new_session() -> dict[str, Any]:
    return {
        "state": "IDLE",
        "base_process_text": "",
        "process_name": None,
        "goal": None,
        "accumulated_answers_text": "",
        "pending_questions": [],
        "last_analysis": None,
        "router_trace": None,
        "task_id": None,
        "run_id": None,
    }


def _load_session(chat_id: str) -> dict[str, Any]:
    row = storage.get_chat_session(chat_id)
    return row.state if row else _new_session()


def _save_session(chat_id: str, session: dict[str, Any]) -> None:
    storage.upsert_chat_session(chat_id, session, task_id=session.get("task_id"))


def _reset_session(chat_id: str) -> None:
    storage.delete_chat_session(chat_id)


def _looks_like_new_process(msg: str) -> bool:
    if _ANSWER_MARKER_RE.search(msg):
        return False
    if len(_ARROW_TOKEN_RE.findall(msg)) >= 2:
        return True
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    step_like_lines = sum(1 for ln in lines if _STEP_LINE_RE.match(ln))
    return bool(len(lines) >= 5 and step_like_lines >= 3)


def _excerpt(text: str, limit: int = 120) -> str:
    return text.replace("\n", " ").strip()[:limit]


def _pick_mermaid(res: AnalysisResult) -> str:
    for d in res.diagrams:
        if isinstance(d, MermaidDiagram):
            return d.code
    return ""


async def _reply_text_safe(message: Any, text: str, *, attempts: int = 3) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            await message.reply_text(text)
            return True
        except RetryAfter as e:
            wait_s = max(1, int(getattr(e, "retry_after", 1)))
            logger.warning(
                "Telegram RetryAfter on reply_text (attempt=%s), sleeping %ss", attempt, wait_s
            )
            await asyncio.sleep(wait_s)
        except (TimedOut, NetworkError) as e:
            logger.warning(
                "Telegram send timeout/network error on reply_text (attempt=%s): %s", attempt, e
            )
            if attempt < attempts:
                await asyncio.sleep(min(2 * attempt, 5))
            else:
                logger.exception("reply_text failed after retries")
                return False
    return False


async def _reply_document_safe(
    message: Any, path: Any, filename: str, *, attempts: int = 3
) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            with path.open("rb") as fh:
                await message.reply_document(document=fh, filename=filename)
            return True
        except RetryAfter as e:
            wait_s = max(1, int(getattr(e, "retry_after", 1)))
            logger.warning(
                "Telegram RetryAfter on reply_document %s (attempt=%s), sleeping %ss",
                filename,
                attempt,
                wait_s,
            )
            await asyncio.sleep(wait_s)
        except (TimedOut, NetworkError) as e:
            logger.warning(
                "Telegram send timeout/network error on reply_document %s (attempt=%s): %s",
                filename,
                attempt,
                e,
            )
            if attempt < attempts:
                await asyncio.sleep(min(2 * attempt, 5))
            else:
                logger.exception("reply_document failed after retries: %s", filename)
                return False
    return False


def _render_reply(res: AnalysisResult, *, max_questions: int = 6) -> str:
    mermaid = _pick_mermaid(res)
    questions = [q for q in res.clarifying_questions if q.critical] + [
        q for q in res.clarifying_questions if not q.critical
    ]
    questions = questions[:max_questions]
    critical_validation: list[Any] = [
        i for i in res.validation_report.issues if getattr(i, "severity", "") == "error"
    ][:5]
    if not critical_validation:
        critical_validation = [
            x
            for x in (res.run_trace.get("validation_issues") or [])
            if isinstance(x, dict) and x.get("severity") == "error"
        ][:5]

    def _fmt_issue(item: Any) -> str:
        if isinstance(item, dict):
            code = str(item.get("code", "ERR"))
            message = str(item.get("message", ""))
            return f"• [{code}] {message}"
        code = str(getattr(item, "code", "ERR"))
        message = str(getattr(item, "message", ""))
        return f"• [{code}] {message}"

    q_block = (
        "\n".join(f"• {q.question}" for q in questions)
        if questions
        else (
            "Ошибки схемы (нужна правка):\n" + "\n".join(_fmt_issue(i) for i in critical_validation)
            if critical_validation
            else "• Критичных вопросов не осталось."
        )
    )

    def _list_block(title: str, items: list[str]) -> str:
        if not items:
            return ""
        subset = items[:4]
        return f"{title}:\n" + "\n".join(f"• {x}" for x in subset) + "\n\n"

    msg = (
        f"TL;DR: {res.tldr}\n\n"
        + _list_block("SLA", res.process_spec.sla)
        + _list_block("Priority Rules", res.process_spec.priority_rules)
        + _list_block("Critical Steps", res.process_spec.critical_steps)
        + _list_block("Правила", res.process_spec.rules)
        + _list_block("Исключения", res.process_spec.exceptions)
        + f"Оставшиеся вопросы:\n{q_block}\n\n"
        + f"Mermaid:\n{mermaid[:2200]}"
    )
    return msg[:3900]


def _process_session_text(
    session: dict[str, Any],
    msg: str,
    *,
    analyze_fn: Callable[[ProcessInput], AnalysisResult] = analyze,
    refine_fn: Callable[..., AnalysisResult] = analyze_refined,
) -> tuple[dict[str, Any], AnalysisResult, Literal["analyze", "refine", "reset_analyze"]]:
    state = str(session.get("state", "IDLE"))
    looks_new = _looks_like_new_process(msg) if state == "WAITING_ANSWERS" else None
    logger.info(
        "router state=%s looks_like_new_process=%s base_excerpt=%r answers_excerpt=%r msg_excerpt=%r",
        state,
        looks_new,
        _excerpt(str(session.get("base_process_text") or "")),
        _excerpt(str(session.get("accumulated_answers_text") or "")),
        _excerpt(msg),
    )

    if state in {"IDLE", "DONE"}:
        res = analyze_fn(ProcessInput(process_text=msg, desired_formats=["mermaid", "bpmn_io"]))
        next_session = _new_session()
        next_session["state"] = "WAITING_ANSWERS"
        next_session["base_process_text"] = msg
        next_session["router_trace"] = {
            "decision": "analyze",
            "looks_like_new_process": False,
            "base_excerpt": _excerpt(msg),
            "answers_excerpt": "",
        }
        return next_session, res, "analyze"

    if looks_new:
        res = analyze_fn(ProcessInput(process_text=msg, desired_formats=["mermaid", "bpmn_io"]))
        next_session = _new_session()
        next_session["state"] = "WAITING_ANSWERS"
        next_session["base_process_text"] = msg
        next_session["router_trace"] = {
            "decision": "reset_analyze",
            "looks_like_new_process": True,
            "base_excerpt": _excerpt(msg),
            "answers_excerpt": "",
        }
        return next_session, res, "reset_analyze"

    base_text = str(session.get("base_process_text") or "")
    accumulated = str(session.get("accumulated_answers_text") or "")
    combined_answers = (accumulated + "\n" + msg).strip() if accumulated else msg
    res = refine_fn(
        base_text=base_text,
        answers_text=combined_answers,
        existing_hint_roles=[],
        desired_formats=["mermaid", "bpmn_io"],
    )
    next_session = dict(session)
    next_session["state"] = "WAITING_ANSWERS" if res.clarifying_questions else "DONE"
    next_session["accumulated_answers_text"] = combined_answers
    next_session["router_trace"] = {
        "decision": "refine",
        "looks_like_new_process": False,
        "base_excerpt": _excerpt(base_text),
        "answers_excerpt": _excerpt(combined_answers),
    }
    return next_session, res, "refine"


def _persist_run(session: dict[str, Any], res: AnalysisResult, base_text: str) -> dict[str, Any]:
    task_id = session.get("task_id")
    if not task_id:
        task = storage.create_task(
            base_text, res.process_spec.roles, meta={"goal": session.get("goal")}
        )
        task_id = task.id
        session["task_id"] = task_id
    run = storage.create_run(task_id, version="v1", status="ok")
    session["run_id"] = run.id
    storage.add_artifact(run.id, "analysis_result", res.model_dump(mode="json"))
    text_files, trace = build_export_file_contents(res)
    for name, text in text_files.items():
        storage.add_artifact(run.id, name, {"text": text})
    storage.add_artifact(run.id, TRACE_FILE_NAME, trace)
    session["last_analysis"] = {
        "tldr": res.tldr,
        "questions": [q.question for q in res.clarifying_questions[:10]],
        "assumptions": res.assumptions[:10],
    }
    session["pending_questions"] = [q.question for q in res.clarifying_questions]
    return session


def _current_analysis_from_session(session: dict[str, Any]) -> AnalysisResult | None:
    base_text = str(session.get("base_process_text") or "").strip()
    if not base_text:
        return None
    answers_text = str(session.get("accumulated_answers_text") or "").strip()
    process_name = session.get("process_name")
    goal = session.get("goal")
    if answers_text:
        return analyze_refined(
            base_text=base_text,
            answers_text=answers_text,
            existing_hint_roles=[],
            process_name=process_name if isinstance(process_name, str) else None,
            goal=goal if isinstance(goal, str) else None,
            desired_formats=["mermaid", "bpmn_io"],
        )
    return analyze(
        ProcessInput(
            process_text=base_text,
            process_name=process_name if isinstance(process_name, str) else None,
            goal=goal if isinstance(goal, str) else None,
            desired_formats=["mermaid", "bpmn_io"],
        )
    )


def _analysis_from_last_run(session: dict[str, Any]) -> AnalysisResult | None:
    run_id = str(session.get("run_id") or "").strip()
    if not run_id:
        return None
    payload = storage.get_latest_run_artifact(run_id, "analysis_result")
    if not payload:
        return None
    try:
        return AnalysisResult.model_validate(payload)
    except Exception:
        return None


def _stored_export_file_payloads(
    session: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any], str] | None:
    run_id = str(session.get("run_id") or "").strip()
    if not run_id:
        return None
    text_files: dict[str, str] = {}
    for name in [x for x in EXPORT_FILE_NAMES if x != TRACE_FILE_NAME]:
        payload = storage.get_latest_run_artifact(run_id, name)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return None
        text_files[name] = payload["text"]
    trace = storage.get_latest_run_artifact(run_id, TRACE_FILE_NAME)
    if trace is None:
        # backward compatibility with old runs
        trace = storage.get_latest_run_artifact(run_id, "run_trace.json")
    if not isinstance(trace, dict):
        return None
    return text_files, trace, run_id


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    if update.message is None:
        return
    await _reply_text_safe(
        update.message,
        "Пришлите описание процесса (на русском). Затем отвечайте на уточняющие вопросы короткими пунктами.\n"
        "Команды: /start, /help, /reset, /done, /export",
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    if update.message is None:
        return
    await _reply_text_safe(
        update.message,
        "Режим работы:\n"
        "1) Первое сообщение — описание процесса\n"
        "2) Затем ответы на вопросы (роли/исходы если/SLA/правила)\n"
        "Команды: /reset — сброс, /done — завершить уточнения, /export — выгрузить артефакты.",
    )


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    chat_id = _chat_key(update)
    if not chat_id:
        return
    if update.message is None:
        return
    _reset_session(chat_id)
    await _reply_text_safe(update.message, "Сессия сброшена. Пришлите новое описание процесса.")


async def done_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    chat_id = _chat_key(update)
    if not chat_id:
        return
    if update.message is None:
        return
    session = _load_session(chat_id)
    session["state"] = "DONE"
    _save_session(chat_id, session)
    await _reply_text_safe(
        update.message, "Ок. Уточнения зафиксированы. Чтобы начать заново — /reset."
    )


async def export_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    chat_id = _chat_key(update)
    if not chat_id or update.message is None:
        return
    session = _load_session(chat_id)
    stored = _stored_export_file_payloads(session)
    used_sqlite_analysis_fallback = False
    if stored is not None:
        text_files, trace, run_id = stored
        out_root = os.path.join(settings.data_dir, "artifacts")
        exported = export_from_file_contents(
            text_files=text_files, run_trace=trace, out_dir=out_root, run_id=run_id
        )
    else:
        # Backward compatibility for older runs: rebuild files from stored analysis_result only (no pipeline rerun / no LLM).
        res = _analysis_from_last_run(session)
        if res is None:
            await _reply_text_safe(
                update.message,
                "Нет экспортируемых артефактов в сессии. Пришлите описание процесса заново.",
            )
            return
        used_sqlite_analysis_fallback = True
        run_id = str(session.get("run_id") or "")
        out_root = os.path.join(settings.data_dir, "artifacts")
        exported = export_analysis_result(result=res, out_dir=out_root, run_id=run_id or None)
    note = (
        "\n(Использован fallback из сохранённого analysis_result для старого run.)"
        if used_sqlite_analysis_fallback
        else ""
    )
    await _reply_text_safe(
        update.message, f"Экспорт готов.\nrun_id={exported.run_id}\npath={exported.run_dir}{note}"
    )
    for name in [
        "process_spec.md",
        "diagram.mmd",
        "automation_backlog.md",
        "clarifying_questions.md",
        TRACE_FILE_NAME,
    ]:
        path = exported.files[name]
        await _reply_document_safe(update.message, path, name)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed_chat(update):
        return
    msg = (update.message.text or "").strip() if update.message else ""
    if not msg:
        return
    chat_id = _chat_key(update)
    if not chat_id:
        return

    request_start = time.perf_counter()
    session = _load_session(chat_id)
    session, res, mode = _process_session_text(session, msg)
    if update.message is None:
        return
    send_start = time.perf_counter()
    if mode == "reset_analyze":
        await _reply_text_safe(
            update.message,
            "Похоже на новый процесс. Начинаю новую сессию.\n\n" + _render_reply(res),
        )
    else:
        await _reply_text_safe(update.message, _render_reply(res))
    telegram_send_ms = int((time.perf_counter() - send_start) * 1000)
    total_handler_ms = int((time.perf_counter() - request_start) * 1000)
    res.timings_ms = dict(res.timings_ms)
    res.timings_ms["telegram_send"] = telegram_send_ms
    res.timings_ms["total_handler_ms"] = total_handler_ms
    res.timings_ms["total_request_ms"] = total_handler_ms  # backward compatibility
    res.run_trace = dict(res.run_trace)
    trace_timings = dict(res.run_trace.get("timings_ms") or {})
    trace_timings["telegram_send"] = telegram_send_ms
    trace_timings["total_handler_ms"] = total_handler_ms
    trace_timings["total_request_ms"] = total_handler_ms
    res.run_trace["timings_ms"] = trace_timings
    session = _persist_run(session, res, base_text=str(session.get("base_process_text") or msg))
    _save_session(chat_id, session)


async def _on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    err = context.error
    if isinstance(err, (TimedOut, NetworkError)):
        logger.warning("Telegram handler network error: %s", err)
        return
    logger.exception("Telegram handler error", exc_info=err)


def main() -> None:
    token = settings.telegram_bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is required (set in .env)")
    app = (
        Application.builder()
        .token(token)
        .connect_timeout(20.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(20.0)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset_cmd))
    app.add_handler(CommandHandler("done", done_cmd))
    app.add_handler(CommandHandler("export", export_cmd))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), on_text))
    app.add_error_handler(_on_error)
    app.run_polling(close_loop=False)


if __name__ == "__main__":
    main()
