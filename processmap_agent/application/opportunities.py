from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from processmap_agent.domain.models import AutomationOpportunity, ProcessInput, ProcessSpec

_SLA_RE = re.compile(r"sla|срок|эскалац|просроч", re.I)
_PAYMENT_RE = re.compile(r"оплат|сч[её]т|инвойс", re.I)
_DOCS_RE = re.compile(r"кп|коммерческ|договор|сч[её]т|документ", re.I)
_SERVICE_RE = re.compile(r"сервис|инцидент|заявк|тикет|обращен", re.I)
_SUPPORT_STEP_RE = re.compile(r"(тикет|поддержк|эскалац|sla)", re.I)


@dataclass(frozen=True)
class OpportunityDraft:
    category: str
    title: str
    what_to_automate: str
    benefit: str
    prerequisites: list[str]
    complexity: str
    risks: list[str]
    keywords: tuple[str, ...]
    impact: int
    effort: int


def _priority(impact: int, effort: int) -> tuple[Literal["high", "medium", "low"], str]:
    score = impact * 2 - effort
    if score >= 6:
        return "high", "Высокий impact при умеренном effort."
    if score >= 4:
        return "medium", "Сбалансированное влияние и сложность."
    return "low", "Низкий net-impact или высокий effort."


def _match_step_ids(spec: ProcessSpec, keywords: tuple[str, ...]) -> list[str]:
    ids: list[str] = []
    for n in spec.nodes:
        if n.type.value != "task":
            continue
        text = n.label.lower()
        if any(k in text for k in keywords):
            ids.append(n.id)
    return ids


def _justify(spec: ProcessSpec, step_ids: list[str], fallback: str) -> list[str]:
    by_id = {n.id: n for n in spec.nodes}
    out: list[str] = []
    for sid in step_ids:
        node = by_id.get(sid)
        if not node:
            continue
        if node.sources:
            src = node.sources[0]
            out.append(f'{sid}: {src.anchor}: "{src.quote}"')
        else:
            out.append(f"{sid}: {node.label}")
    return out or [fallback]


def _find_support_step_ids(spec: ProcessSpec) -> list[str]:
    ids: list[str] = []
    for n in spec.nodes:
        if n.type.value != "task":
            continue
        if _SUPPORT_STEP_RE.search(n.label) or bool(n.meta.get("support_shadow")):
            ids.append(n.id)
    return ids


def suggest_opportunities(inp: ProcessInput, spec: ProcessSpec) -> list[AutomationOpportunity]:
    text = inp.process_text.lower()
    has_sales = bool(_DOCS_RE.search(text) or _PAYMENT_RE.search(text))
    has_service = bool(
        _SERVICE_RE.search(text) or _SLA_RE.search(text) or inp.sla_hours is not None
    )

    drafts: list[OpportunityDraft] = [
        OpportunityDraft(
            category="integration",
            title="Интеграция CRM/почты/телефонии для автопередачи данных",
            what_to_automate="Синхронизация карточки клиента и статусов этапов между системами.",
            benefit="Меньше ручных переносов и потерь контекста.",
            prerequisites=["Доступ к API CRM/почты/телефонии", "Справочник статусов"],
            complexity="M",
            risks=["Ошибочный маппинг полей между системами"],
            keywords=("crm", "заявк", "клиент", "данн"),
            impact=5,
            effort=3,
        ),
        OpportunityDraft(
            category="documents",
            title="Автогенерация КП/договора/счета",
            what_to_automate="Создание документов из шаблонов по данным сделки.",
            benefit="Снижение времени на подготовку коммерческих документов.",
            prerequisites=["Шаблоны документов", "Поля данных сделки/клиента"],
            complexity="M",
            risks=["Устаревшие шаблоны", "Ошибки в реквизитах"],
            keywords=("кп", "договор", "счет", "счёт"),
            impact=5,
            effort=2,
        ),
        OpportunityDraft(
            category="payments",
            title="Контроль выставления и оплаты счетов",
            what_to_automate="Триггеры на отправку счета, напоминания и автообновление статуса оплаты.",
            benefit="Ускорение cashflow и снижение просрочек.",
            prerequisites=["Интеграция с биллингом/банком", "Правила напоминаний"],
            complexity="M",
            risks=["Шум от лишних напоминаний"],
            keywords=("счет", "счёт", "оплат"),
            impact=5,
            effort=3,
        ),
        OpportunityDraft(
            category="sla",
            title="SLA-контроль и эскалации",
            what_to_automate="Таймеры SLA, автонапоминания и автоэскалации ответственным.",
            benefit="Снижение количества просроченных этапов.",
            prerequisites=["Матрица SLA/приоритетов", "Каналы уведомлений"],
            complexity="S",
            risks=["Неправильная калибровка SLA"],
            keywords=("sla", "срок", "эскалац", "приоритет"),
            impact=5,
            effort=2,
        ),
        OpportunityDraft(
            category="routing",
            title="Автоназначение задач по роли и приоритету",
            what_to_automate="Распределение заявок по правилам маршрутизации и загрузке.",
            benefit="Сокращение времени реакции и ручной координации.",
            prerequisites=["Матрица ролей", "Правила приоритизации"],
            complexity="M",
            risks=["Перегрузка отдельных ролей при плохих правилах"],
            keywords=("менедж", "юрист", "бухгалтер", "приоритет"),
            impact=4,
            effort=3,
        ),
        OpportunityDraft(
            category="validation",
            title="Автопроверка полноты данных перед переходами",
            what_to_automate="Валидация обязательных полей и документов на gateway-переходах.",
            benefit="Меньше возвратов и ошибок на поздних шагах.",
            prerequisites=["Чек-листы обязательных полей", "Правила переходов"],
            complexity="S",
            risks=["Ложные блокировки при слишком жестких правилах"],
            keywords=("провер", "документ", "данн"),
            impact=4,
            effort=2,
        ),
        OpportunityDraft(
            category="service",
            title="Автосоздание тикетов и обновление статусов сервиса",
            what_to_automate="Создание/обновление тикета в сервисной системе по событиям процесса.",
            benefit="Единый трек исполнения и меньше ручных обновлений.",
            prerequisites=["Интеграция с service desk", "Шаблон статусов"],
            complexity="M",
            risks=["Дубли тикетов без дедупликации"],
            keywords=("сервис", "инцидент", "тикет", "заявк"),
            impact=4,
            effort=3,
        ),
        OpportunityDraft(
            category="rpa",
            title="RPA для legacy-шагов без API",
            what_to_automate="Роботизация повторяемых переносов данных в системах без интеграций.",
            benefit="Сокращение ручных операций до появления API.",
            prerequisites=["Стабильный UI legacy-систем", "Мониторинг ошибок робота"],
            complexity="L",
            risks=["Ломкость сценариев при изменении интерфейса"],
            keywords=("перенест", "ввод", "таблиц", "excel"),
            impact=3,
            effort=4,
        ),
    ]

    # Sales and service focus: keep universal baseline + domain-specific relevance.
    selected: list[OpportunityDraft] = []
    for d in drafts:
        if d.category in {"documents", "payments"} and not has_sales:
            continue
        if d.category in {"service", "sla"} and not has_service:
            continue
        selected.append(d)

    if len(selected) < 5:
        selected = drafts[:5]

    opps: list[AutomationOpportunity] = []
    support_step_ids = _find_support_step_ids(spec)
    support_from_exceptions = any(_SUPPORT_STEP_RE.search(x) for x in (spec.exceptions or []))
    for idx, d in enumerate(selected[:10], start=1):
        step_ids = _match_step_ids(spec, d.keywords)
        if d.category == "sla":
            if support_step_ids:
                step_ids = list(dict.fromkeys(support_step_ids + step_ids))
            elif (spec.sla or support_from_exceptions) and step_ids:
                step_ids = list(dict.fromkeys(step_ids))
        priority, reason = _priority(d.impact, d.effort)
        opps.append(
            AutomationOpportunity(
                id="OPP_SLA_MONITOR" if d.category == "sla" else f"OPP-{idx:02d}",
                related_step_ids=step_ids,
                category=d.category,
                opportunity=d.title,
                what_to_automate=d.what_to_automate,
                benefit=d.benefit,
                prerequisites=d.prerequisites,
                complexity=d.complexity,  # type: ignore[arg-type]
                risks=d.risks,
                justification=_justify(
                    spec, step_ids, f"Опирается на общую структуру процесса: {spec.name}."
                ),
                impact=d.impact,
                effort=d.effort,
                priority=priority,
                priority_reason=reason,
            )
        )
    return opps
