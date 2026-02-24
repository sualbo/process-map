from __future__ import annotations

import hashlib
import re
import time
import uuid
from typing import Any, Literal

from processmap_agent.adapters.llm.base import LLMClient
from processmap_agent.adapters.llm.openai_client import OpenAIResponsesClient
from processmap_agent.application.llm_extractor import extract_process_with_llm
from processmap_agent.application.opportunities import suggest_opportunities
from processmap_agent.application.parser import parse_process_text
from processmap_agent.application.renderers.bpmn_io import render_bpmn_io_model
from processmap_agent.application.renderers.mermaid import render_mermaid
from processmap_agent.application.validator import validate_spec
from processmap_agent.config import settings
from processmap_agent.domain.models import (
    AnalysisResult,
    AutomationOpportunity,
    BpmnIoModel,
    ClarifyingQuestion,
    MermaidDiagram,
    NodeType,
    ProcessEdge,
    ProcessInput,
    ProcessNode,
    ProcessSpec,
    SourceRef,
)

_SALES_RULE_RE = re.compile(r"кп|договор|сч[её]т|оплат", re.I)
_SLA_RE = re.compile(r"\bsla\b|срок|час|минут", re.I)
_PRIORITY_RE = re.compile(r"\b(p\d+|pn)\b|приоритет", re.I)
_SLA_METRIC_RE = re.compile(
    r"(?:<=|≤|до)?\s*\d+\s*(?:(?:раб(?:\.|оч(?:их|ие)?)?)\s*)?(?:минут|мин|часа|часов|час|дня|дней|дн)\b",
    re.I,
)
_SUPPORT_RE = re.compile(r"(тикет|поддержк|эскалац|sla)", re.I)
_ACTOR_PREFIX_RE = re.compile(
    r"^\s*(клиент|оператор(?:\s+техподдержки)?|менеджер|юрист|бухгалтерия|администратор|руководитель)\b",
    re.I,
)
_INSTRUCTION_RE = re.compile(r"^\s*(сделай|убери|перегенер|построй|исправь)\b", re.I | re.M)
_Q_PREFIX_RE = re.compile(r"^\s*q\d+\s*[:.)-]?\s*", re.I)
_ANSWER_SECTION_MARKERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bроли\b", re.I), "roles"),
    (re.compile(r"\bусловия\b|\bисходы\b", re.I), "conditions"),
    (re.compile(r"\bsla\b", re.I), "sla"),
    (re.compile(r"\bправила\b", re.I), "rules"),
    (re.compile(r"критич", re.I), "critical"),
    (re.compile(r"входн(ые)? данные|^входы?\b|inputs?", re.I), "inputs"),
    (re.compile(r"выходн(ые)?|^выходы?\b|outputs?", re.I), "outputs"),
    (re.compile(r"исключ", re.I), "exceptions"),
    (re.compile(r"приоритет|p\d+|pn", re.I), "priority"),
]
_RULE_HINT_RE = re.compile(r"верси[яи]\s+в\s+crm|согласован", re.I)
_RULES_SECTION_RE = re.compile(r"^\s*(?:правила(?:\s+кп|\s+подготовки)?|rules?)\s*:?\s*$", re.I)
_RULES_SECTION_INLINE_RE = re.compile(
    r"^\s*(?:правила(?:\s+кп|\s+подготовки)?|rules?)\s*:\s*(.+)$", re.I
)
_RULES_STOP_SECTION_RE = re.compile(
    r"^\s*(?:sla|приоритет(?:ы)?|критич(?:н(?:ые)? шаги?)?|исключения?|входные данные|выходные данные|roles?|условия)\s*:?\s*$",
    re.I,
)
_RULE_LIST_ITEM_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)-])\s*(.+?)\s*$")
_RULE_FALLBACK_LINE_RE = re.compile(
    r"(шаблон|верси[яи]\s+в\s+crm|скидк|срок действия|согласован|нестандарт|коммерческ|кп|договор)",
    re.I,
)


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _build_llm_client() -> LLMClient | None:
    if settings.llm_provider.lower() != "openai":
        return None
    if not settings.openai_api_key:
        return None
    return OpenAIResponsesClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
    )


def _normalize_desired_formats(
    desired_formats: list[str] | None,
) -> list[Literal["mermaid", "bpmn_io"]]:
    out: list[Literal["mermaid", "bpmn_io"]] = []
    for x in desired_formats or ["mermaid", "bpmn_io"]:
        if x == "mermaid":
            out.append("mermaid")
        elif x == "bpmn_io":
            out.append("bpmn_io")
    return out or ["mermaid"]


def _infer_roles_from_text(text: str) -> list[str]:
    roles = []
    for role in ["Клиент", "Менеджер", "Юрист", "Бухгалтерия", "Оператор", "Система"]:
        if role.lower() in text.lower():
            roles.append(role)
    return roles


def extract_rules_from_answers(answers_text: str) -> list[str]:
    if not answers_text.strip():
        return []
    lines = answers_text.splitlines()
    collected: list[str] = []
    in_rules = False
    freeform_lines_taken = 0
    input_like_re = re.compile(r"\b(?:телефон|email|e-mail|инн|кпп|огрн|р/с|расчетн)\b", re.I)
    pdn_re = re.compile(r"(пдн|согласие|персональн)", re.I)
    for raw_line in lines:
        line = _strip_q_prefix(raw_line).strip()
        if not line:
            if in_rules:
                break
            continue
        inline = _RULES_SECTION_INLINE_RE.match(line)
        if inline:
            in_rules = True
            tail = inline.group(1).strip()
            if tail:
                for part in [p.strip() for p in tail.split(";") if p.strip()]:
                    collected.append(part)
            continue
        if _RULES_SECTION_RE.match(line):
            in_rules = True
            continue
        if in_rules:
            if _RULES_STOP_SECTION_RE.match(line):
                break
            item_match = _RULE_LIST_ITEM_RE.match(line)
            if item_match:
                collected.append(item_match.group(1).strip())
            elif (
                _RULES_SECTION_RE.match(line)
                or _RULES_SECTION_INLINE_RE.match(line)
                or re.match(r"^\s*[A-Za-zА-Яа-я].*:\s*$", line)
            ):
                break
            elif (
                freeform_lines_taken < 2
                and len(line) <= 200
                and not _PRIORITY_RE.search(line)
                and not _SLA_METRIC_RE.search(line)
                and "sla" not in line.lower()
                and not input_like_re.search(line)
                and not pdn_re.search(line)
            ):
                collected.append(line)
                freeform_lines_taken += 1
            if item_match:
                continue
            if not item_match and line and not _RULE_LIST_ITEM_RE.match(line):
                # In a rules section we prefer bullet/numbered items, but allow a couple of
                # short plain-text rule lines if they don't look like SLA/priority/inputs.
                continue

    deduped: list[str] = []
    seen: set[str] = set()
    for item in collected:
        s = re.sub(r"\s+", " ", item).strip(" ;")
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(s)
    return deduped[:10]


def _strip_q_prefix(line: str) -> str:
    return _Q_PREFIX_RE.sub("", line).strip()


def _detect_answer_section(line: str) -> str | None:
    for pattern, section in _ANSWER_SECTION_MARKERS:
        if pattern.search(line):
            return section
    return None


def _iter_answer_chunks(answers_text: str) -> list[tuple[str | None, str]]:
    chunks: list[tuple[str | None, str]] = []
    current_section: str | None = None
    for raw_line in answers_text.splitlines():
        if not raw_line.strip():
            continue
        line = _strip_q_prefix(raw_line)
        if not line:
            continue
        line_no_bullet = re.sub(r"^\s*(?:[-•]|\d+[.)-])\s*", "", line).strip()
        if not line_no_bullet:
            continue
        if ":" in line_no_bullet:
            head, tail = [x.strip() for x in line_no_bullet.split(":", 1)]
            head_section = _detect_answer_section(head)
            if head_section:
                current_section = head_section
                if tail:
                    for part in [p.strip() for p in tail.split(";") if p.strip()]:
                        chunks.append((current_section, part))
                continue
        line_section = _detect_answer_section(line_no_bullet)
        if line_section:
            current_section = line_section
        for part in [p.strip() for p in line_no_bullet.split(";") if p.strip()]:
            chunks.append((current_section, part))
    return chunks


def _extract_sla_from_nodes(spec: ProcessSpec) -> ProcessSpec:
    sla_items = list(spec.sla)
    remove_node_ids: set[str] = set()

    for n in spec.nodes:
        if n.type.value not in {"task", "gateway"}:
            continue
        label = n.label.strip()
        if not label:
            continue
        m_inline = re.search(r"(?i)\s*[;,.]\s*sla\s*:\s*(.+)$", label)
        if m_inline:
            item = f"SLA: {m_inline.group(1).strip()}"
            if item not in sla_items:
                sla_items.append(item)
            n.label = re.sub(r"(?i)\s*[;,.]\s*sla\s*:\s*.+$", "", label).strip(" ;,.")
            continue
        m_only = re.match(r"(?i)^\s*sla\s*:\s*(.+)$", label)
        if m_only:
            item = f"SLA: {m_only.group(1).strip()}"
            if item not in sla_items:
                sla_items.append(item)
            if n.type.value == "task":
                remove_node_ids.add(n.id)

    if not remove_node_ids:
        spec.sla = list(dict.fromkeys(sla_items))[:10]
        return spec

    incoming: dict[str, list[Any]] = {}
    outgoing: dict[str, list[Any]] = {}
    for e in spec.edges:
        incoming.setdefault(e.target, []).append(e)
        outgoing.setdefault(e.source, []).append(e)

    new_edges = [
        e for e in spec.edges if e.source not in remove_node_ids and e.target not in remove_node_ids
    ]
    seen = {(e.source, e.target, e.condition or "") for e in new_edges}
    for node_id in remove_node_ids:
        for ein in incoming.get(node_id, []):
            for eout in outgoing.get(node_id, []):
                key = (ein.source, eout.target, ein.condition or "")
                if key in seen:
                    continue
                seen.add(key)
                new_edges.append(
                    eout.model_copy(
                        update={
                            "id": f"E{uuid.uuid4().hex[:10]}",
                            "source": ein.source,
                            "condition": ein.condition,
                        }
                    )
                )

    spec.nodes = [n for n in spec.nodes if n.id not in remove_node_ids]
    spec.edges = new_edges
    spec.sla = list(dict.fromkeys(sla_items))[:10]
    return spec


def _normalize_sla_items(spec: ProcessSpec) -> tuple[ProcessSpec, int]:
    kept_sla: list[str] = []
    moved_to_rules: list[str] = list(spec.rules)
    priority_rules = list(spec.priority_rules)
    filtered_out = 0
    for item in spec.sla:
        raw = str(item).strip()
        lowered = raw.lower()
        if not raw:
            continue
        if _PRIORITY_RE.search(raw):
            if raw not in priority_rules:
                priority_rules.append(raw)
            filtered_out += 1
            continue
        if _SLA_METRIC_RE.search(raw):
            kept_sla.append(raw)
            continue
        if _SLA_RE.search(lowered):
            # Mention of SLA without measurable metric -> move to rules
            if raw not in moved_to_rules:
                moved_to_rules.append(raw)
            filtered_out += 1
            continue
        if "->" in raw or "→" in raw or "⇒" in raw or "➜" in raw:
            if raw not in moved_to_rules:
                moved_to_rules.append(raw)
            filtered_out += 1
            continue
        if raw not in moved_to_rules:
            moved_to_rules.append(raw)
        filtered_out += 1
    spec.sla = list(dict.fromkeys(kept_sla))[:10]
    spec.rules = list(dict.fromkeys(moved_to_rules))[:10]
    spec.priority_rules = list(dict.fromkeys(priority_rules))[:10]
    return spec, filtered_out


def _infer_outputs_from_spec(spec: ProcessSpec) -> ProcessSpec:
    if spec.outputs:
        return spec
    labels = " | ".join(
        [n.label.lower() for n in spec.nodes if n.type.value in {"task", "gateway"} and n.label]
    )
    out: list[str] = []
    if "акт" in labels:
        out.append("Подписанный акт")
    if "закрыва" in labels:
        out.append("Сделка закрыта")
    if "оплач" in labels:
        out.append("Статус оплаты: Оплачено")
    if "договор" in labels:
        out.append("Согласованный/подписанный договор")
    spec.outputs = list(dict.fromkeys(out))[:5]
    return spec


def _infer_critical_steps(spec: ProcessSpec) -> ProcessSpec:
    current = list(dict.fromkeys([x.strip() for x in spec.critical_steps if str(x).strip()]))
    if len(current) >= 6:
        spec.critical_steps = current[:10]
        return spec
    labels = [
        n.label.strip()
        for n in spec.nodes
        if n.type.value == "task"
        and n.id not in {spec.start_node_id, spec.end_node_id}
        and n.label.strip()
    ]
    preferred = [
        r"заявк|лид|квалиф",
        r"встреч|звон",
        r"кп|коммерческ",
        r"скидк",
        r"договор",
        r"сч[её]т",
        r"оплат",
        r"внедр|назначить\s+пм",
        r"акт",
        r"закрыва",
    ]
    for pattern in preferred:
        for label in labels:
            if re.search(pattern, label, re.I) and label not in current:
                current.append(label)
                break
        if len(current) >= 10:
            break
    if len(current) < 6:
        for label in labels:
            if label not in current:
                current.append(label)
            if len(current) >= 10:
                break
    spec.critical_steps = current[:10]
    return spec


def _normalize_exception_text(s: str) -> str:
    text = str(s).strip()
    if not text:
        return ""
    if any(x in text for x in ["->", "→", "⇒", "➜"]):
        return ""
    text = re.sub(r"[;,]\s*\?$", "?", text)
    text = re.sub(r"\?{2,}$", "?", text)
    text = re.sub(r"\s+", " ", text).strip(" ;,")
    if text.lower().startswith("поддержка/sla:"):
        text = re.sub(r"(?i)^поддержка/sla:\s*", "", text).strip()
        if not _ACTOR_PREFIX_RE.search(text):
            text = f"Оператор техподдержки {text}".strip()
    text = re.sub(r"^(Оператор техподдержки)\s+Техподдержки\b", r"\1", text, flags=re.I)
    if not _ACTOR_PREFIX_RE.search(text):
        lowered = text.lower()
        if re.search(r"(реквизит|сч[её]т|оплат|возврат)", lowered):
            text = f"Бухгалтерия {text}"
        elif re.search(r"(отказ|встреч|кп|скидк)", lowered):
            text = f"Менеджер {text}"
        elif re.search(r"(тикет|sla|эскалац|жалоб|поддержк)", lowered):
            text = f"Оператор техподдержки {text}"
    text = re.sub(r"[;,]\s*\?$", "?", text)
    text = re.sub(r"\?{2,}$", "?", text)
    text = text.strip(" ;,")
    if not text:
        return ""
    return text[0].upper() + text[1:]


def _normalize_exceptions(spec: ProcessSpec) -> ProcessSpec:
    normalized: list[str] = []
    seen_keys: set[str] = set()
    for item in spec.exceptions:
        n = _normalize_exception_text(item)
        if not n:
            continue
        if any(x in n for x in ["->", "→", "⇒", "➜"]):
            continue
        key = re.sub(r"[^a-zа-я0-9]+", "", n.lower())
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        normalized.append(n)
    spec.exceptions = normalized[:7]
    return spec


def _dedupe_support_from_exceptions(spec: ProcessSpec) -> ProcessSpec:
    support_node = next(
        (n for n in spec.nodes if n.type.value == "task" and _SUPPORT_RE.search(n.label)),
        None,
    )
    if support_node is None:
        return spec

    def _key(x: str) -> str:
        return re.sub(r"[^a-zа-я0-9]+", "", x.lower())

    support_key = _key(support_node.label)
    cleaned: list[str] = []
    removed_support_exception = False
    for item in spec.exceptions:
        item_s = str(item).strip()
        if not item_s:
            continue
        item_key = _key(item_s)
        if item_key and (
            item_key == support_key or support_key in item_key or item_key in support_key
        ):
            removed_support_exception = True
            continue
        lowered = item_s.lower()
        if "параллельно" in lowered and _SUPPORT_RE.search(item_s):
            removed_support_exception = True
            continue
        cleaned.append(item_s)
    if removed_support_exception and not any(_SUPPORT_RE.search(x) for x in cleaned):
        cleaned.append("Support/SLA работает параллельно основному процессу")
    spec.exceptions = list(dict.fromkeys(cleaned))[:7]
    return spec


def _remove_support_steps_to_exceptions(spec: ProcessSpec) -> tuple[ProcessSpec, int]:
    support_nodes = [
        n
        for n in spec.nodes
        if n.type.value == "task"
        and _SUPPORT_RE.search(n.label)
        and "поддержка/sla:" not in n.label.lower()
    ]
    if not support_nodes:
        return spec, 0
    support_ids = {n.id for n in support_nodes}
    incoming: dict[str, list[Any]] = {}
    outgoing: dict[str, list[Any]] = {}
    for e in spec.edges:
        incoming.setdefault(e.target, []).append(e)
        outgoing.setdefault(e.source, []).append(e)
    new_edges = [
        e for e in spec.edges if e.source not in support_ids and e.target not in support_ids
    ]
    seen = {(e.source, e.target, e.condition or "") for e in new_edges}
    for node in support_nodes:
        for ein in incoming.get(node.id, []):
            for eout in outgoing.get(node.id, []):
                key = (ein.source, eout.target, ein.condition or "")
                if key in seen:
                    continue
                seen.add(key)
                new_edges.append(
                    eout.model_copy(
                        update={
                            "id": f"E{uuid.uuid4().hex[:10]}",
                            "source": ein.source,
                            "condition": ein.condition,
                        }
                    )
                )
        exception_item = f"Поддержка/SLA: {node.label} (параллельно основному процессу)"
        if exception_item not in spec.exceptions:
            spec.exceptions.append(exception_item)
    spec.nodes = [n for n in spec.nodes if n.id not in support_ids]
    spec.edges = new_edges
    spec.exceptions = list(dict.fromkeys(spec.exceptions))[:7]
    return spec, len(support_nodes)


def _ensure_support_shadow_node(
    spec: ProcessSpec, *, force: bool = False, answers_text: str | None = None
) -> tuple[ProcessSpec, int]:
    has_support_context = force or any(_SUPPORT_RE.search(x) for x in spec.exceptions)
    if not has_support_context:
        return spec, 0
    existing = [
        n
        for n in spec.nodes
        if n.type.value == "task" and (_SUPPORT_RE.search(n.label) or n.meta.get("support_shadow"))
    ]
    if existing:
        return spec, 0
    shadow_id = "N_SUPPORT_SHADOW"
    while any(n.id == shadow_id for n in spec.nodes):
        shadow_id = f"N_SUPPORT_SHADOW_{uuid.uuid4().hex[:4]}"
    support_hint = next((x for x in spec.exceptions if _SUPPORT_RE.search(x)), "")
    if answers_text and answers_text.strip():
        anchor = "Derived from answers"
        quote = answers_text.strip().replace("\n", " ")[:220]
        source_id = "A001"
    else:
        anchor = "Derived from exceptions"
        quote = support_hint[:220] if support_hint else "Support/SLA контур выведен из процесса"
        source_id = "X001"
    spec.nodes.append(
        ProcessNode(
            id=shadow_id,
            type=NodeType.task,
            label="Оператор техподдержки принимает тикеты и при риске SLA делает эскалацию",
            role="Оператор техподдержки",
            sources=[SourceRef(source_id=source_id, anchor=anchor, quote=quote)],
            meta={"support_shadow": True, "detached": True},
        )
    )
    if "Оператор техподдержки" not in spec.roles:
        spec.roles.append("Оператор техподдержки")
    anchor_id = _find_support_anchor_id(spec, shadow_id)
    if anchor_id:
        spec.edges.append(
            ProcessEdge(
                id=f"E{uuid.uuid4().hex[:10]}",
                source=anchor_id,
                target=shadow_id,
                style="dashed",
            )
        )
        spec.edges.append(
            ProcessEdge(
                id=f"E{uuid.uuid4().hex[:10]}",
                source=shadow_id,
                target=anchor_id,
                style="dashed",
            )
        )
    return spec, 1


def _find_support_anchor_id(spec: ProcessSpec, support_id: str) -> str | None:
    task_nodes = [
        n
        for n in spec.nodes
        if n.type.value == "task" and n.id != support_id and not bool(n.meta.get("support_shadow"))
    ]
    for n in task_nodes:
        if re.search(r"внедр|назначить\s+пм|\bpm\b", n.label, re.I):
            return n.id
    return task_nodes[0].id if task_nodes else spec.start_node_id


def _safe_fill_rules(spec: ProcessSpec, answers_text: str) -> None:
    if spec.rules:
        return
    if not answers_text.strip():
        return

    in_rules = False
    items: list[str] = []
    for line in answers_text.splitlines():
        s = line.strip()
        if not s:
            if in_rules and items:
                break
            continue
        low = s.lower()
        if any(h in low for h in ["правила кп", "правила подготовки", "правила", "rules"]):
            in_rules = True
            continue
        if in_rules and any(
            k in low
            for k in ["sla", "приоритет", "критич", "исключ", "вход", "выход", "роли", "условия"]
        ):
            break
        if in_rules and (s.startswith(("-", "•", "*")) or re.match(r"^\d+[.)-]\s+", s)):
            item = re.sub(r"^([-•*]|\d+[.)-])\s*", "", s).strip()
            if item:
                items.append(item)

    if not items:
        kw = (
            "шаблон",
            "версия",
            "crm",
            "скидк",
            "срок действия",
            "соглас",
            "нестандарт",
            "кп",
            "договор",
            "сч",
            "оплат",
        )
        for line in answers_text.splitlines():
            s = line.strip(" -•\t")
            low = s.lower()
            if not s:
                continue
            if any(x in low for x in kw):
                if _PRIORITY_RE.search(low) or "приоритет" in low:
                    continue
                if _SLA_METRIC_RE.search(low) or "sla" in low:
                    continue
                items.append(s)

    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        key = re.sub(r"[^a-zа-я0-9]+", "", x.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(x)
    spec.rules = out[:10]


def _rebalance_rules_inputs(spec: ProcessSpec) -> None:
    pdn_re = re.compile(r"(пдн|согласие|персональн)", re.I)
    moved: list[str] = []
    kept_rules: list[str] = []
    for r in spec.rules:
        if pdn_re.search(r):
            moved.append(r)
        else:
            kept_rules.append(r)
    if not moved:
        return
    spec.rules = kept_rules

    def _key(x: str) -> str:
        return re.sub(r"[^a-zа-я0-9]+", "", x.lower())

    existing = {_key(x) for x in spec.inputs}
    for x in moved:
        k = _key(x)
        if k and k not in existing:
            spec.inputs.append(x)
            existing.add(k)


def _safe_augment_rules_from_answers(spec: ProcessSpec, answers_text: str) -> None:
    if spec.rules:
        return
    if not answers_text.strip():
        return

    header_re = re.compile(
        r"^\s*(правила(?:\s+кп|\s+подготовки|\s+договора)?|rules?)\s*:?\s*$", re.I
    )
    stop_re = re.compile(
        r"^\s*(sla|приоритет(?:ы)?|критич|исключ|вход|выход|roles?|условия)\b.*:?\s*$",
        re.I,
    )
    item_re = re.compile(r"^\s*(?:[-•*]|\d+[.)-])\s*(.+?)\s*$")
    input_like_re = re.compile(r"\b(?:телефон|email|e-mail|инн|кпп|огрн|р/с|расчетн)\b", re.I)
    pdn_re = re.compile(r"(пдн|согласие|персональн)", re.I)

    items: list[str] = []
    in_rules = False
    for line in answers_text.splitlines():
        s = line.strip()
        if not s:
            if in_rules and items:
                break
            continue
        if header_re.match(s):
            in_rules = True
            continue
        if in_rules and stop_re.match(s):
            break
        if in_rules:
            m = item_re.match(s)
            if not m:
                continue
            item = m.group(1).strip()
            if not item:
                continue
            if _PRIORITY_RE.search(item) or "приоритет" in item.lower():
                continue
            if _SLA_METRIC_RE.search(item) or "sla" in item.lower():
                continue
            if input_like_re.search(item):
                continue
            if pdn_re.search(item):
                continue
            items.append(item)

    if not items:
        kw = (
            "кп",
            "коммерческ",
            "шаблон",
            "версия",
            "crm",
            "скидк",
            "срок действия",
            "договор",
            "нестандарт",
            "соглас",
        )
        for line in answers_text.splitlines():
            s = line.strip(" -•*\t")
            low = s.lower()
            if not s:
                continue
            if not any(k in low for k in kw):
                continue
            if _PRIORITY_RE.search(low) or "приоритет" in low:
                continue
            if _SLA_METRIC_RE.search(low) or "sla" in low:
                continue
            if input_like_re.search(low):
                continue
            if pdn_re.search(low):
                continue
            items.append(s)
            if len(items) >= 8:
                break

    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        key = re.sub(r"[^a-zа-я0-9]+", "", x.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(x.strip())
    if out:
        spec.rules = out[:10]

def _safe_infer_rules_from_base_process(spec: ProcessSpec, base_text: str) -> None:
    """
    Safe fallback: if rules are still empty, infer a few obvious rules from the base process text.
    Does NOT modify anything else and only runs when spec.rules == [].
    """
    if spec.rules:
        return
    if not base_text.strip():
        return

    candidates: list[str] = []

    # Split base process text into rough "segments" by arrow-like tokens.
    segments = [
        p.strip()
        for p in re.split(r"\s*(?:->|→|⇒|➜)\s*", base_text)
        if p and p.strip()
    ]

    for seg in segments:
        low = seg.lower()

        # КП по шаблону
        if "по шаблону" in low and ("кп" in low or "коммерческ" in low):
            candidates.append("КП готовится по шаблону.")

        # Фиксация в CRM (версии/статусы/причины)
        if "crm" in low or "в crm" in low:
            if "причин" in low and "отказ" in low:
                candidates.append("Причины отказа фиксируются в CRM.")
            if ("верси" in low and ("кп" in low or "договор" in low or "акт" in low)) or (
                "верси" in low and "crm" in low
            ):
                candidates.append("Актуальные версии документов ведутся в CRM.")
            # общий, если вообще есть CRM-фиксации
            if "фиксир" in low:
                candidates.append("Ключевые статусы и результаты фиксируются в CRM.")

        # Скидка и согласование
        if "скидк" in low and "соглас" in low and ("администр" in low or "руковод" in low):
            m = re.search(r"скидк\w*.*?>\s*(\d+)\s*%?", low)
            if m:
                candidates.append(
                    f"Скидки >{m.group(1)}% требуют согласования у администратора/руководителя."
                )
            else:
                candidates.append("Скидки выше порога требуют согласования у администратора/руководителя.")

        # Счёт после реквизитов/подтверждения
        if ("сч" in low or "счет" in low) and "реквиз" in low and ("после" in low or "только" in low):
            candidates.append("Счёт выставляется после получения реквизитов и подтверждения КП.")

    # Dedupe + limit
    out: list[str] = []
    seen: set[str] = set()
    for x in candidates:
        key = re.sub(r"[^a-zа-я0-9]+", "", x.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(x)

    if out:
        spec.rules = out[:10]


def _repair_support_node_sources_from_base_text(spec: ProcessSpec, base_text: str) -> ProcessSpec:
    if not base_text.strip():
        return spec

    support_nodes = [
        n for n in spec.nodes if n.type.value == "task" and _SUPPORT_RE.search(n.label)
    ]
    if not support_nodes:
        return spec

    def _has_support_keywords(text: str) -> bool:
        return bool(_SUPPORT_RE.search(text or ""))

    base_candidates: list[str] = []
    for line in base_text.splitlines():
        parts = [p.strip() for p in re.split(r"\s*(?:->|→|⇒|➜)\s*", line) if p.strip()]
        base_candidates.extend(parts or ([line.strip()] if line.strip() else []))
    support_quote = next((c for c in base_candidates if _has_support_keywords(c)), "")

    for node in support_nodes:
        src0 = node.sources[0] if node.sources else None
        needs_repair = False
        if (
            src0 is None
            or src0.anchor == "Derived from answers"
            and not _has_support_keywords(src0.quote)
        ):
            needs_repair = True
        if not needs_repair:
            continue
        if support_quote:
            node.sources = [
                SourceRef(
                    source_id="B001",
                    anchor="Base process text",
                    quote=support_quote[:220],
                )
            ]
        elif src0 and src0.anchor == "Derived from answers":
            node.sources = [
                SourceRef(
                    source_id=src0.source_id or "A001",
                    anchor=src0.anchor,
                    quote=node.label[:220],
                    text_start=src0.text_start,
                    text_end=src0.text_end,
                )
            ]
        elif not node.sources:
            node.sources = [SourceRef(source_id="X001", anchor="Derived", quote=node.label[:220])]
    return spec


_BRANCH_TASK_ID_RE = re.compile(r"^N(?P<num>\d{3})(?P<suffix>[A-Z]+)$")
_GATEWAY_ID_RE = re.compile(r"^G(?P<num>\d{3})$")


def reindex_spec_ids(spec: ProcessSpec) -> tuple[ProcessSpec, dict[str, str]]:
    mapping: dict[str, str] = {}
    gateway_num_by_old: dict[str, int] = {}
    gw_counter = 0
    task_counter = 0

    for n in spec.nodes:
        if n.id in {spec.start_node_id, spec.end_node_id}:
            mapping[n.id] = n.id
            continue
        if n.type.value == "gateway":
            gw_counter += 1
            gateway_num_by_old[n.id] = gw_counter
            mapping[n.id] = f"G{gw_counter:03d}"

    for n in spec.nodes:
        if n.id in mapping:
            continue
        if n.type.value != "task":
            mapping[n.id] = n.id
            continue
        branch_match = _BRANCH_TASK_ID_RE.match(n.id)
        if branch_match:
            old_gw_id = f"G{branch_match.group('num')}"
            gw_num = gateway_num_by_old.get(old_gw_id)
            if gw_num is not None:
                mapping[n.id] = f"N{gw_num:03d}{branch_match.group('suffix')}"
                continue
        task_counter += 1
        mapping[n.id] = f"N{task_counter:03d}"

    for n in spec.nodes:
        n.id = mapping.get(n.id, n.id)
    for e in spec.edges:
        e.source = mapping.get(e.source, e.source)
        e.target = mapping.get(e.target, e.target)
    spec.start_node_id = mapping.get(spec.start_node_id, spec.start_node_id)
    spec.end_node_id = mapping.get(spec.end_node_id, spec.end_node_id)
    return spec, {k: v for k, v in mapping.items() if k != v}


def _remap_opportunity_step_ids(
    opps: list[AutomationOpportunity], mapping: dict[str, str]
) -> list[AutomationOpportunity]:
    if not mapping:
        return opps
    for opp in opps:
        remapped = [mapping.get(sid, sid) for sid in opp.related_step_ids]
        opp.related_step_ids = list(dict.fromkeys(remapped))
        if opp.justification:
            updated: list[str] = []
            for j in opp.justification:
                new_j = j
                for old_id, new_id in mapping.items():
                    if old_id in new_j:
                        new_j = re.sub(rf"\b{re.escape(old_id)}\b", new_id, new_j)
                updated.append(new_j)
            opp.justification = updated
    return opps


def _overlay_answers_metadata(spec: ProcessSpec, answers_text: str) -> ProcessSpec:
    if not answers_text.strip():
        return spec
    original_rules = list(spec.rules)
    roles = list(dict.fromkeys(spec.roles + _infer_roles_from_text(answers_text)))
    rules = list(spec.rules)
    sla = list(spec.sla)
    exceptions = list(spec.exceptions)
    inputs = list(spec.inputs)
    outputs = list(spec.outputs)
    priority_rules = list(spec.priority_rules)
    critical_steps = list(spec.critical_steps)
    assumptions = list(spec.assumptions)
    for section, raw in _iter_answer_chunks(answers_text):
        lowered = raw.lower()
        if _INSTRUCTION_RE.match(raw):
            assumptions.append(f"Инструкция пользователя не включена в шаги процесса: {raw}")
            continue
        if section == "roles":
            roles = list(dict.fromkeys(roles + _infer_roles_from_text(raw)))
            continue
        if section == "priority" or _PRIORITY_RE.search(lowered):
            if raw not in priority_rules:
                priority_rules.append(raw)
            continue
        if (
            section == "rules"
            or "правил" in lowered
            or _SALES_RULE_RE.search(lowered)
            or _RULE_HINT_RE.search(lowered)
        ):
            if raw not in rules:
                rules.append(raw)
            continue
        if section == "sla" or ("sla" in lowered or _SLA_METRIC_RE.search(lowered)):
            if raw not in sla:
                sla.append(raw)
            continue
        if (
            section == "exceptions"
            or "исключ" in lowered
            or "ошиб" in lowered
            or "эскалац" in lowered
        ):
            if raw not in exceptions:
                exceptions.append(raw)
            continue
        if section == "inputs" or "вход" in lowered or "input" in lowered:
            if raw not in inputs:
                inputs.append(raw)
            continue
        if (
            section == "outputs"
            or "выход" in lowered
            or "output" in lowered
            or "результат" in lowered
        ):
            if raw not in outputs:
                outputs.append(raw)
            continue
        if (section == "critical" or "критич" in lowered) and raw not in critical_steps:
            critical_steps.append(raw)
            continue
        if section == "conditions":
            continue
    if not rules:
        extracted_rules = extract_rules_from_answers(answers_text)
        if extracted_rules:
            rules.extend(extracted_rules)
    if not rules:
        fallback_rules: list[str] = []
        for raw_line in answers_text.splitlines():
            line = _strip_q_prefix(raw_line).strip()
            if not line:
                continue
            if _RULES_STOP_SECTION_RE.match(line):
                continue
            item_match = _RULE_LIST_ITEM_RE.match(line)
            candidate = (item_match.group(1) if item_match else line).strip()
            if not candidate:
                continue
            if _PRIORITY_RE.search(candidate):
                continue
            if _SLA_METRIC_RE.search(candidate) and "sla" in candidate.lower():
                continue
            if _RULE_FALLBACK_LINE_RE.search(candidate):
                fallback_rules.append(candidate)
            if len(fallback_rules) >= 8:
                break
        if fallback_rules:
            rules.extend(fallback_rules)
    spec.roles = roles
    rules_ci: list[str] = []
    seen_rule_keys: set[str] = set()
    for rule in rules:
        rule_s = str(rule).strip()
        if not rule_s:
            continue
        key = re.sub(r"\s+", " ", rule_s.lower())
        if key in seen_rule_keys:
            continue
        seen_rule_keys.add(key)
        rules_ci.append(rule_s)
    if not rules_ci and original_rules:
        for rule in original_rules:
            rule_s = str(rule).strip()
            if not rule_s:
                continue
            key = re.sub(r"\s+", " ", rule_s.lower())
            if key in seen_rule_keys:
                continue
            seen_rule_keys.add(key)
            rules_ci.append(rule_s)
    spec.rules = rules_ci[:10]
    spec.sla = sla[:10]
    spec.exceptions = list(dict.fromkeys(exceptions))[:7]
    spec.inputs = list(dict.fromkeys(inputs))[:10]
    spec.outputs = list(dict.fromkeys(outputs))[:10]
    spec.priority_rules = list(dict.fromkeys(priority_rules))[:10]
    spec.critical_steps = list(dict.fromkeys(critical_steps))[:10]
    spec.assumptions = list(dict.fromkeys(assumptions))
    return spec


def _answered_flags(
    inp: ProcessInput, spec: ProcessSpec, answers_text: str | None = None
) -> dict[str, bool]:
    combined = " ".join(
        [
            inp.process_text,
            answers_text or "",
            " ".join(spec.rules),
            " ".join(spec.sla),
            " ".join(spec.exceptions),
            " ".join(spec.inputs),
            " ".join(spec.outputs),
            " ".join(spec.priority_rules),
            " ".join(spec.critical_steps),
            " ".join(spec.roles),
        ]
    ).lower()
    gateways = [n for n in spec.nodes if n.type.value == "gateway"]
    gateway_ok = True
    for g in gateways:
        outgoing = [e for e in spec.edges if e.source == g.id]
        if len(outgoing) < 2 or not all((e.condition or "").strip() for e in outgoing):
            gateway_ok = False
            break
    return {
        "roles": bool(spec.roles),
        "sla": bool(spec.sla) or "sla" in combined or "срок" in combined,
        "sales_docs": all(x in combined for x in ["кп", "договор"])
        and ("счет" in combined or "счёт" in combined),
        "payment": "оплат" in combined,
        "gateway_outcomes": gateway_ok and bool(gateways),
        "exceptions": len(spec.exceptions) >= 1 or "исключ" in combined,
        "inputs": bool(spec.inputs) or "вход" in combined or "input" in combined,
        "outputs": bool(spec.outputs) or "выход" in combined or "output" in combined,
        "source_of_truth": "источник истины" in combined or "crm" in combined or "erp" in combined,
        "priorities": bool(spec.priority_rules) or "приоритет" in combined or "p1" in combined,
        "critical_steps": bool(spec.critical_steps) or "критич" in combined,
        "escalations": "эскалац" in combined,
    }


def _clarify_questions(
    inp: ProcessInput, spec: ProcessSpec, answers_text: str | None = None
) -> list[ClarifyingQuestion]:
    questions: list[ClarifyingQuestion] = []
    text = inp.process_text.lower()
    is_sales = bool(re.search(r"кп|коммерческ|договор|сч[её]т|оплат", text))
    is_service = bool(re.search(r"sla|срок|приоритет|эскалац|сервис|инцидент|заявк", text))
    answered = _answered_flags(inp, spec, answers_text)

    if not answered["roles"]:
        questions.append(
            ClarifyingQuestion(
                question="Какие роли участвуют в процессе (кто делает шаги)?",
                rationale="Для дорожек/ответственных и корректной карты процесса.",
                priority="high",
                critical=True,
            )
        )
    if "если" in text and not answered["gateway_outcomes"]:
        questions.append(
            ClarifyingQuestion(
                question="Для каждого условия 'если' укажите минимум 2 исхода и критерии перехода.",
                rationale="Явные ветвления нужны для workshop-карты без двусмысленности.",
                priority="high",
                critical=True,
            )
        )
    if not answered["sla"] and inp.sla_hours is None:
        questions.append(
            ClarifyingQuestion(
                question="Есть ли SLA/сроки для ключевых этапов (например, ответ клиенту за N часов)?",
                rationale="Это помогает найти точки автоматизации и эскалации.",
                priority="low",
            )
        )

    if is_sales:
        if not answered["sales_docs"]:
            questions.append(
                ClarifyingQuestion(
                    question="Какие правила подготовки/согласования КП и договора?",
                    rationale="Чтобы отразить обязательные артефакты продаж.",
                    priority="high",
                    critical=True,
                )
            )
        if not answered["payment"]:
            questions.append(
                ClarifyingQuestion(
                    question="Какой процесс выставления счёта и фиксации оплаты?",
                    rationale="Для шагов счёт/оплата и автоматизаций cashflow.",
                    priority="high",
                    critical=True,
                )
            )
    if is_service:
        if not answered["priorities"]:
            questions.append(
                ClarifyingQuestion(
                    question="Как присваивается приоритет заявки (P1..Pn)?",
                    rationale="Нужно для маршрутизации и SLA.",
                    priority="high",
                    critical=True,
                )
            )
        if not answered["escalations"]:
            questions.append(
                ClarifyingQuestion(
                    question="Какие правила эскалации при риске SLA breach?",
                    rationale="Без этого нельзя корректно показать исключения.",
                    priority="high",
                    critical=True,
                )
            )

    filler: list[ClarifyingQuestion] = []
    if not answered["inputs"]:
        filler.append(
            ClarifyingQuestion(
                question="Какие входные данные обязательны на старте процесса?",
                rationale="Нужно для валидации полноты и снижения возвратов.",
                priority="medium",
            )
        )
    if not answered["exceptions"]:
        filler.append(
            ClarifyingQuestion(
                question="Какие 3-7 исключений встречаются чаще всего и как вы их обрабатываете?",
                rationale="Исключения обязательны для workshop-уровня.",
                priority="high",
                critical=True,
            )
        )
    if not answered["source_of_truth"]:
        filler.append(
            ClarifyingQuestion(
                question="Какие системы являются источником истины по статусам?",
                rationale="Важно для интеграций и трассируемости.",
                priority="medium",
            )
        )
    min_questions = 0 if answers_text else 5
    while len(questions) < min_questions and filler:
        nxt = filler[len(questions) % len(filler)]
        if nxt.question not in {q.question for q in questions}:
            questions.append(nxt)
        else:
            break
    if (
        not answers_text
        and not answered["critical_steps"]
        and len([q for q in questions if q.critical]) < 3
    ):
        questions.append(
            ClarifyingQuestion(
                question="Какие шаги считаются критичными и не могут быть опущены?",
                rationale="Нужно избежать выдуманных критичных этапов.",
                priority="high",
                critical=True,
            )
        )
    return questions[: (6 if answers_text else 15)]


def _process_spec_md(spec: ProcessSpec, assumptions: list[str]) -> str:
    lines = [f"# {spec.name}", "", "## Steps"]
    for n in spec.nodes:
        if n.type.value not in {"task", "gateway"}:
            continue
        role = n.role or "Не указан"
        lines.append(f"- {n.id}: {n.label} (исполнитель: {role})")
    lines.extend(["", "## Inputs"])
    lines.extend([f"- {x}" for x in spec.inputs] or ["- Не выделены."])
    lines.extend(["", "## Outputs"])
    lines.extend([f"- {x}" for x in spec.outputs] or ["- Не выделены."])
    lines.extend(["", "## Rules"])
    lines.extend([f"- {x}" for x in spec.rules] or ["- Не выделены."])
    lines.extend(["", "## SLA"])
    lines.extend([f"- {x}" for x in spec.sla] or ["- Не выделены."])
    lines.extend(["", "## Priority Rules"])
    lines.extend([f"- {x}" for x in spec.priority_rules] or ["- Не выделены."])
    lines.extend(["", "## Critical Steps"])
    lines.extend([f"- {x}" for x in spec.critical_steps] or ["- Не выделены."])
    lines.extend(["", "## Exceptions"])
    lines.extend(
        [f"- {x}" for x in spec.exceptions] or ["- Не выделены из входа, требуется уточнение."]
    )
    lines.extend(["", "## Sources"])
    for n in spec.nodes:
        if n.type.value not in {"task", "gateway"}:
            continue
        if n.sources:
            src = n.sources[0]
            lines.append(f'- {n.id}: {src.anchor} -> "{src.quote}"')
        else:
            lines.append(f"- {n.id}: (no source; derived)")
    if assumptions:
        lines.extend(["", "## Assumptions"])
        lines.extend([f"- {a}" for a in assumptions])
    return "\n".join(lines).strip() + "\n"


def _automation_backlog_md(opps: list[Any]) -> str:
    lines = ["# Automation Backlog", ""]
    for o in opps:
        steps = ", ".join(o.related_step_ids) if o.related_step_ids else "Не привязано"
        lines.append(f"## {o.id or 'OPP'}: {o.opportunity}")
        lines.append(f"- Category: {o.category}")
        lines.append(f"- Steps: {steps}")
        lines.append(f"- What: {o.what_to_automate or o.opportunity}")
        lines.append(f"- Benefit: {o.benefit}")
        lines.append(f"- Impact/Effort: {o.impact}/{o.effort}")
        lines.append(f"- Priority: {o.priority} ({o.priority_reason or ''})")
        lines.append(f"- Prerequisites: {', '.join(o.prerequisites)}")
        lines.append(f"- Risks: {', '.join(o.risks)}")
        lines.append("- Justification:")
        for j in o.justification:
            lines.append(f"  - {j}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _clarifying_questions_md(questions: list[ClarifyingQuestion]) -> str:
    lines = ["# Clarifying Questions", ""]
    for idx, q in enumerate(questions, start=1):
        critical = " [CRITICAL]" if q.critical else ""
        rationale = f" — {q.rationale}" if q.rationale else ""
        lines.append(f"{idx}. ({q.priority}){critical} {q.question}{rationale}")
    return "\n".join(lines).strip() + "\n"


def _run_trace(
    inp: ProcessInput,
    spec: ProcessSpec,
    opps: list[Any],
    *,
    answers_text: str | None = None,
    mode: str = "analyze",
    timings_ms: dict[str, int] | None = None,
    validation_issues: list[dict[str, Any]] | None = None,
    validation_checks: dict[str, bool] | None = None,
    counts_sla_filtered_out: int = 0,
    id_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    source_segments: list[dict[str, Any]] = []
    seen: set[str] = set()
    for n in spec.nodes:
        for s in n.sources:
            if s.source_id in seen:
                continue
            seen.add(s.source_id)
            source_segments.append(
                {
                    "source_id": s.source_id,
                    "anchor": s.anchor,
                    "quote": s.quote,
                    "text_start": s.text_start,
                    "text_end": s.text_end,
                }
            )
    node_trace = [
        {"node_id": n.id, "label": n.label, "sources": [s.source_id for s in n.sources]}
        for n in spec.nodes
        if n.type.value in {"task", "gateway"}
    ]
    opp_trace = [
        {
            "opportunity_id": o.id,
            "title": o.opportunity,
            "related_step_ids": o.related_step_ids,
            "justification": o.justification,
        }
        for o in opps
    ]
    base_hash = hashlib.sha1(inp.process_text.encode("utf-8")).hexdigest()[:12]
    answers_hash = (
        hashlib.sha1((answers_text or "").encode("utf-8")).hexdigest()[:12]
        if answers_text is not None
        else ""
    )
    return {
        "mode": mode,
        "input_excerpt": inp.process_text[:1000],
        "answers_excerpt": (answers_text or "")[:1000],
        "base_hash": base_hash,
        "answers_hash": answers_hash,
        "counts_sla_filtered_out": counts_sla_filtered_out,
        "timings_ms": dict(timings_ms or {}),
        "validation_issues": list(validation_issues or []),
        "validation_checks": dict(validation_checks or {}),
        "id_mapping": dict(id_mapping or {}),
        "id_mapping_size": len(id_mapping or {}),
        "source_segments": source_segments,
        "node_trace": node_trace,
        "opportunity_trace": opp_trace,
    }

def _polish_support_sources_from_base_segments(
    spec: ProcessSpec, run_trace: dict[str, Any]
) -> None:
    """
    Cosmetic: improve SourceRef for support/SLA steps (e.g. N014) by pointing to the
    most relevant base source segment (tickets/escalation), if present.

    Safe: does nothing if no better segment exists.
    """
    support_re = re.compile(r"(тикет|поддержк|эскалац|sla)", re.I)

    # Source segments are stored in run_trace["source_segments"] as list[dict]
    segments = run_trace.get("source_segments") or []
    if not isinstance(segments, list) or not segments:
        return

    def seg_text(seg: dict[str, Any]) -> str:
        return str(seg.get("text") or seg.get("quote") or "")

    # Choose the best matching segment: prefer ones that mention tickets/escalation explicitly
    scored: list[tuple[int, dict[str, Any]]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        txt = seg_text(seg)
        low = txt.lower()
        if not support_re.search(low):
            continue

        score = 0
        if "тикет" in low:
            score += 3
        if "эскалац" in low:
            score += 3
        if "поддерж" in low:
            score += 2
        if "sla" in low:
            score += 1
        scored.append((score, seg))

    if not scored:
        return

    scored.sort(key=lambda x: x[0], reverse=True)
    best = scored[0][1]

    best_ref = SourceRef(
        source_id=str(best.get("id") or best.get("source_id") or "S???"),
        anchor=str(best.get("anchor") or "Base segment"),
        quote=str(best.get("quote") or best.get("text") or "")[:220],
        text_start=best.get("text_start"),
        text_end=best.get("text_end"),
    )

    for n in spec.nodes:
        if n.type.value != "task":
            continue
        if not support_re.search(n.label):
            continue

        # If current source is derived-from-answers or looks unrelated, replace it
        if not n.sources:
            n.sources = [best_ref]
            continue

        cur = n.sources[0]
        cur_q = (cur.quote or "").lower()
        # replace if current quote doesn't mention ticket/escalation/support at all
        if not support_re.search(cur_q):
            n.sources = [best_ref]


def _build_spec(
    inp: ProcessInput,
    *,
    answers_text: str | None = None,
    llm_client: LLMClient | None = None,
) -> tuple[ProcessSpec, dict[str, int]]:
    timings: dict[str, int] = {}
    client = llm_client or _build_llm_client()
    if client is not None:
        llm_start = time.perf_counter()
        spec = extract_process_with_llm(
            llm_client=client,
            base_process_text=inp.process_text,
            user_answers_text=answers_text,
            roles_hint=inp.roles,
            sla_hours=inp.sla_hours,
            process_name=inp.process_name,
        )
        llm_ms = _elapsed_ms(llm_start)
        timings["llm_call"] = llm_ms
        timings["llm_extract"] = llm_ms
        timings["extract_process_with_llm"] = llm_ms
        return spec, timings
    parse_start = time.perf_counter()
    spec = parse_process_text(inp)
    parse_ms = _elapsed_ms(parse_start)
    timings["segment_build"] = parse_ms
    timings["preprocess_split_exceptions"] = parse_ms
    timings["parse_process_text"] = parse_ms
    if answers_text:
        overlay_start = time.perf_counter()
        spec = _overlay_answers_metadata(spec, answers_text)
        timings["overlay_answers_metadata"] = _elapsed_ms(overlay_start)
    return spec, timings


def _analyze_core(
    inp: ProcessInput,
    *,
    answers_text: str | None = None,
    llm_client: LLMClient | None = None,
    mode: str,
) -> AnalysisResult:
    timings_ms: dict[str, int] = {}
    counts_sla_filtered_out = 0
    id_mapping: dict[str, str] = {}
    build_spec_start = time.perf_counter()
    spec, spec_timings = _build_spec(inp, answers_text=answers_text, llm_client=llm_client)
    timings_ms.update(spec_timings)
    timings_ms["build_spec"] = _elapsed_ms(build_spec_start)
    strip_sla_start = time.perf_counter()
    spec = _extract_sla_from_nodes(spec)
    timings_ms["extract_sla_from_labels"] = _elapsed_ms(strip_sla_start)
    sla_norm_start = time.perf_counter()
    spec, counts_sla_filtered_out = _normalize_sla_items(spec)
    timings_ms["normalize_sla_items"] = _elapsed_ms(sla_norm_start)
    support_start = time.perf_counter()
    spec, support_removed = _remove_support_steps_to_exceptions(spec)
    timings_ms["support_postprocess"] = _elapsed_ms(support_start)
    if support_removed:
        timings_ms["support_nodes_removed"] = support_removed
    exceptions_norm_start = time.perf_counter()
    spec = _normalize_exceptions(spec)
    timings_ms["normalize_exceptions"] = _elapsed_ms(exceptions_norm_start)
    support_shadow_start = time.perf_counter()
    spec, support_shadow_added = _ensure_support_shadow_node(
        spec, force=bool(support_removed), answers_text=answers_text
    )
    timings_ms["support_shadow_node"] = _elapsed_ms(support_shadow_start)
    if support_shadow_added:
        timings_ms["support_shadow_added"] = support_shadow_added
    support_ex_dedupe_start = time.perf_counter()
    spec = _dedupe_support_from_exceptions(spec)
    timings_ms["support_exceptions_dedupe"] = _elapsed_ms(support_ex_dedupe_start)
    support_source_repair_start = time.perf_counter()
    spec = _repair_support_node_sources_from_base_text(spec, inp.process_text)
    timings_ms["support_source_ref_repair"] = _elapsed_ms(support_source_repair_start)
    outputs_start = time.perf_counter()
    spec = _infer_outputs_from_spec(spec)
    timings_ms["infer_outputs"] = _elapsed_ms(outputs_start)
    critical_start = time.perf_counter()
    spec = _infer_critical_steps(spec)
    timings_ms["infer_critical_steps"] = _elapsed_ms(critical_start)
    rules_fallback_start = time.perf_counter()
    _safe_fill_rules(spec, answers_text or "")
    _rebalance_rules_inputs(spec)
    _safe_augment_rules_from_answers(spec, answers_text or "")
    _rebalance_rules_inputs(spec)
    _safe_infer_rules_from_base_process(spec, inp.process_text)
    _rebalance_rules_inputs(spec)
    timings_ms["rules_fallback_from_answers"] = _elapsed_ms(rules_fallback_start)
    reindex_start = time.perf_counter()
    spec, id_mapping = reindex_spec_ids(spec)
    timings_ms["reindex_spec_ids"] = _elapsed_ms(reindex_start)
    validate_start = time.perf_counter()
    validation = validate_spec(spec)
    timings_ms["validate_spec"] = _elapsed_ms(validate_start)

    diagrams: list[MermaidDiagram | BpmnIoModel] = []
    if "mermaid" in inp.desired_formats:
        mermaid_start = time.perf_counter()
        diagrams.append(MermaidDiagram(code=render_mermaid(spec)))
        timings_ms["render_mermaid"] = _elapsed_ms(mermaid_start)
    if "bpmn_io" in inp.desired_formats:
        bpmn_start = time.perf_counter()
        diagrams.append(BpmnIoModel(model=render_bpmn_io_model(spec)))
        timings_ms["render_bpmn_io"] = _elapsed_ms(bpmn_start)

    opps_start = time.perf_counter()
    opps = suggest_opportunities(inp, spec)
    timings_ms["suggest_opportunities"] = _elapsed_ms(opps_start)
    timings_ms["opps"] = timings_ms["suggest_opportunities"]
    questions = _clarify_questions(inp, spec, answers_text=answers_text)
    assumptions = list(dict.fromkeys(spec.assumptions))
    sales_expected = bool(
        re.search(r"продаж|клиент|кп|договор|сч[её]т|оплат", inp.process_text.lower())
    )
    combined_lower = f"{inp.process_text}\n{answers_text or ''}".lower()

    if sales_expected:
        for keyword, message in [
            ("кп", "Вход/уточнения не содержат явного шага или правила для КП."),
            ("договор", "Вход/уточнения не содержат явного шага или правила для договора."),
            ("сч", "Вход/уточнения не содержат явного шага или правила для счета."),
            ("оплат", "Вход/уточнения не содержат явного шага или факта оплаты."),
        ]:
            if keyword not in combined_lower:
                assumptions.append(message)

    md_start = time.perf_counter()
    process_spec_md = _process_spec_md(spec, assumptions)
    automation_backlog_md = _automation_backlog_md(opps)
    clarifying_questions_md = _clarifying_questions_md(questions)
    timings_ms["build_markdown_strings"] = _elapsed_ms(md_start)
    timings_ms["md_build"] = timings_ms["build_markdown_strings"]

    trace_start = time.perf_counter()
    run_trace = _run_trace(
        inp,
        spec,
        opps,
        answers_text=answers_text,
        mode=mode,
        timings_ms=timings_ms,
        validation_issues=[i.model_dump(mode="json") for i in validation.issues],
        validation_checks=validation.checks,
        counts_sla_filtered_out=counts_sla_filtered_out,
        id_mapping=id_mapping,
    )
    _polish_support_sources_from_base_segments(spec, run_trace)
    timings_ms["write_trace"] = _elapsed_ms(trace_start)
    timings_ms["validate"] = timings_ms["validate_spec"]
    if "overlay_answers_metadata" in timings_ms:
        timings_ms["overlay_answers"] = timings_ms["overlay_answers_metadata"]
    if "render_bpmn_io" in timings_ms:
        timings_ms["render_bpmn"] = timings_ms["render_bpmn_io"]
    if "extract_process_with_llm" in timings_ms:
        timings_ms["parse"] = timings_ms["extract_process_with_llm"]
    elif "parse_process_text" in timings_ms:
        timings_ms["parse"] = timings_ms["parse_process_text"]
    run_trace["timings_ms"] = dict(timings_ms)

    tldr = (
        f"Процесс: {spec.name}. Шагов: {len([n for n in spec.nodes if n.type.value == 'task'])}. "
        f"Ролей: {len(spec.roles)}. Возможностей автоматизации: {len(opps)}."
    )
    return AnalysisResult(
        tldr=tldr,
        process_spec=spec,
        diagrams=diagrams,
        automation_opportunities=opps,
        clarifying_questions=questions,
        validation_report=validation,
        assumptions=assumptions,
        process_spec_md=process_spec_md,
        automation_backlog_md=automation_backlog_md,
        clarifying_questions_md=clarifying_questions_md,
        timings_ms=timings_ms,
        run_trace=run_trace,
    )


def analyze(inp: ProcessInput) -> AnalysisResult:
    return _analyze_core(inp, mode="analyze")


def analyze_refined(
    *,
    base_text: str,
    answers_text: str,
    existing_hint_roles: list[str] | None = None,
    sla_hours: int | None = None,
    process_name: str | None = None,
    goal: str | None = None,
    desired_formats: list[str] | None = None,
    llm_client: LLMClient | None = None,
) -> AnalysisResult:
    inp = ProcessInput(
        process_text=base_text,
        roles=existing_hint_roles or [],
        sla_hours=sla_hours,
        process_name=process_name,
        goal=goal,
        desired_formats=_normalize_desired_formats(desired_formats),
    )
    return _analyze_core(inp, answers_text=answers_text, llm_client=llm_client, mode="refine")
