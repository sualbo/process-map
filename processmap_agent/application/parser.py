from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from processmap_agent.domain.models import (
    NodeType,
    ProcessEdge,
    ProcessInput,
    ProcessNode,
    ProcessSpec,
    SourceRef,
)

_ARROW_RE = re.compile(r"(?:\s*(?:->|→|⇒|➜)\s*)+")
_SENTENCE_SPLIT_RE = re.compile(r"[.\n]+")
_EXCEPTION_RE = re.compile(
    r"(ошиб|отказ|не удалось|просроч|возврат|эскалац|жалоб|претенз|нет данных)", re.I
)
_IF_THEN_ELSE_RE = re.compile(
    r"если\s+(?P<cond>.+?)\s+то\s+(?P<yes>.+?)\s+(?:иначе|в противном случае)\s+(?P<no>.+)",
    re.I,
)
_IF_COMMA_ELSE_RE = re.compile(
    r"если\s+(?P<cond>[^,]+?)\s*,\s*(?P<yes>.+?)\s*(?:;|,)\s*(?:иначе|в противном случае)\s+(?P<no>.+)",
    re.I,
)
_ROLE_PREFIX_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*клиент\s*[:\-]\s*(?P<body>.+)$", re.I), "Клиент"),
    (re.compile(r"^\s*оператор\s*[:\-]\s*(?P<body>.+)$", re.I), "Оператор"),
    (re.compile(r"^\s*менеджер\s*[:\-]\s*(?P<body>.+)$", re.I), "Менеджер"),
    (re.compile(r"^\s*юрист\s*[:\-]\s*(?P<body>.+)$", re.I), "Юрист"),
    (re.compile(r"^\s*бухгалтерия\s*[:\-]\s*(?P<body>.+)$", re.I), "Бухгалтерия"),
    (re.compile(r"^\s*руководитель\s*[:\-]\s*(?P<body>.+)$", re.I), "Руководитель"),
    (re.compile(r"^\s*администратор\s*[:\-]\s*(?P<body>.+)$", re.I), "Администратор"),
    (re.compile(r"^\s*клиент\b\s+(?P<body>.+)$", re.I), "Клиент"),
    (re.compile(r"^\s*оператор\b\s+(?P<body>.+)$", re.I), "Оператор"),
    (re.compile(r"^\s*менеджер\b\s+(?P<body>.+)$", re.I), "Менеджер"),
    (re.compile(r"^\s*юрист\b\s+(?P<body>.+)$", re.I), "Юрист"),
    (re.compile(r"^\s*бухгалтерия\b\s+(?P<body>.+)$", re.I), "Бухгалтерия"),
    (re.compile(r"^\s*администратор\b\s+(?P<body>.+)$", re.I), "Администратор"),
    (re.compile(r"^\s*руководитель\b\s+(?P<body>.+)$", re.I), "Руководитель"),
]
_LEADING_ACTOR_RE = re.compile(
    r"^\s*(клиент|оператор|менеджер|юрист|бухгалтерия|администратор|руководитель)\b",
    re.I,
)
_TERMINAL_LABEL_RE = re.compile(r"\b(отказ|закрыть|закрываем|заверш|конец|end)\b", re.I)


@dataclass(frozen=True)
class ParsedStep:
    label: str
    role: str | None
    raw: str
    source: SourceRef


def _guess_role(text: str, roles: list[str]) -> str | None:
    lowered = text.lower()
    prefix_map = [
        (r"^\s*клиент\b", "Клиент"),
        (r"^\s*менедж", "Менеджер"),
        (r"^\s*оператор\b", "Оператор"),
        (r"^\s*бухгалтер", "Бухгалтерия"),
        (r"^\s*юрист\b", "Юрист"),
        (r"^\s*админ", "Администратор"),
        (r"^\s*руковод", "Руководитель"),
    ]
    for prefix_pattern, role in prefix_map:
        if re.search(prefix_pattern, lowered):
            return role
    # heuristic: common Russian role keywords
    common = [
        ("клиент", "Клиент"),
        ("менедж", "Менеджер"),
        ("оператор", "Оператор"),
        ("бухгалтер", "Бухгалтерия"),
        ("юрист", "Юрист"),
        ("админ", "Администратор"),
        ("склад", "Склад"),
        ("курьер", "Курьер"),
    ]
    for needle, role in common:
        if needle in lowered:
            return role
    return None


def _extract_role_prefix(text: str) -> tuple[str | None, str]:
    for pattern, role in _ROLE_PREFIX_PATTERNS:
        m = pattern.match(text.strip())
        if m:
            body = m.group("body").strip()
            return role, body or text
    return None, text


def _normalize_label(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip("—-•*\t ")
    s = re.sub(r"[;,]\s*\?$", "?", s)
    s = re.sub(r"\?{2,}$", "?", s)
    s = s.strip(" ;,")
    if not s:
        return "Шаг"
    # Capitalize first letter for readability
    return s[0].upper() + s[1:]


def _invert_condition_clause(clause: str) -> str | None:
    raw = clause.strip().strip("?").strip()
    if not raw:
        return None
    m_lt = re.match(r"^(?P<lhs>.+?)\s*<\s*(?P<rhs>.+)$", raw, re.I)
    if m_lt:
        return f"{m_lt.group('lhs').strip()} ≥ {m_lt.group('rhs').strip()}"
    m_gt = re.match(r"^(?P<lhs>.+?)\s*>\s*(?P<rhs>.+)$", raw, re.I)
    if m_gt:
        return f"{m_gt.group('lhs').strip()} ≤ {m_gt.group('rhs').strip()}"
    m_no = re.match(r"^нет\s+(?P<body>.+)$", raw, re.I)
    if m_no:
        body = m_no.group("body").strip()
        return f"{body} есть" if body else None
    m_not = re.match(r"^не\s+(?P<body>.+)$", raw, re.I)
    if m_not:
        body = m_not.group("body").strip()
        return body or None
    return None


def _invert_condition_text(cond: str) -> str | None:
    clauses = [c.strip() for c in re.split(r"\s+или\s+", cond.strip(), flags=re.I) if c.strip()]
    if not clauses:
        return None
    inverted: list[str] = []
    for clause in clauses:
        inv = _invert_condition_clause(clause)
        if not inv:
            return None
        inverted.append(inv)
    return _normalize_label(" и ".join(inverted))


def _build_segments(text: str) -> list[tuple[str, int, int]]:
    segments: list[tuple[str, int, int]] = []
    idx = 0
    while idx < len(text):
        next_arrow = _ARROW_RE.search(text, idx)
        next_dot = _SENTENCE_SPLIT_RE.search(text, idx)
        split_at = None
        split_end = None
        if next_arrow and next_dot:
            if next_arrow.start() < next_dot.start():
                split_at = next_arrow.start()
                split_end = next_arrow.end()
            else:
                split_at = next_dot.start()
                split_end = next_dot.end()
        elif next_arrow:
            split_at = next_arrow.start()
            split_end = next_arrow.end()
        elif next_dot:
            split_at = next_dot.start()
            split_end = next_dot.end()
        if split_at is None or split_end is None:
            break
        chunk = text[idx:split_at].strip()
        if chunk:
            chunk_start = text.find(chunk, idx, split_at + len(chunk))
            segments.append((chunk, chunk_start, chunk_start + len(chunk)))
        idx = split_end
    tail = text[idx:].strip()
    if tail:
        tail_start = text.find(tail, idx)
        segments.append((tail, tail_start, tail_start + len(tail)))
    return segments


def _extract_exceptions(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        for raw in [s.strip() for s in line.split(";") if s.strip()]:
            if len(raw) > 240:
                continue
            if _ARROW_RE.search(raw):
                continue
            if _EXCEPTION_RE.search(raw):
                found.append(raw)
    deduped = list(dict.fromkeys(found))
    return deduped[:7]


def _split_process_and_exception_lines(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    if not lines:
        return text, []
    saw_arrow_line = False
    process_lines: list[str] = []
    exception_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if process_lines and process_lines[-1] != "":
                process_lines.append("")
            continue
        has_arrow = bool(_ARROW_RE.search(stripped))
        if has_arrow:
            saw_arrow_line = True
            process_lines.append(line)
            continue
        if saw_arrow_line and _EXCEPTION_RE.search(stripped):
            exception_lines.append(stripped)
            continue
        process_lines.append(line)
    process_text = "\n".join(process_lines).strip()
    return process_text, list(dict.fromkeys(exception_lines))


def _parse_if_then_else(raw: str) -> tuple[str, str, str] | None:
    stripped = raw.strip()
    m = _IF_THEN_ELSE_RE.search(stripped)
    if not m:
        m = _IF_COMMA_ELSE_RE.search(stripped)
    if not m:
        return None
    cond = _normalize_label(m.group("cond"))
    yes = _normalize_label(m.group("yes").strip(" ;"))
    no = _normalize_label(m.group("no").strip(" ;"))
    if not cond or not yes or not no:
        return None
    return (cond, yes, no)


def _is_terminal(label: str) -> bool:
    return bool(_TERMINAL_LABEL_RE.search(label))


def _split_multiactor_segments(segment: str, start: int, end: int) -> list[tuple[str, int, int]]:
    parts = [p.strip() for p in segment.split(";") if p.strip()]
    if len(parts) <= 1:
        return [(segment, start, end)]
    out: list[tuple[str, int, int]] = []
    cursor = 0
    for part in parts:
        if out and not _LEADING_ACTOR_RE.search(part):
            prev_text, prev_start, prev_end = out[-1]
            merged = f"{prev_text}; {part}"
            merged_end_rel = segment.lower().find(part.lower(), cursor)
            if merged_end_rel < 0:
                merged_end = prev_end
            else:
                merged_end = start + merged_end_rel + len(part)
                cursor = merged_end_rel + len(part)
            out[-1] = (merged, prev_start, merged_end)
            continue
        rel_idx = segment.lower().find(part.lower(), cursor)
        if rel_idx < 0:
            rel_idx = cursor
        part_start = start + rel_idx
        part_end = part_start + len(part)
        out.append((part, part_start, part_end))
        cursor = rel_idx + len(part)
    return out


def _extract_leading_actor_or_guess(text: str, roles: list[str]) -> tuple[str | None, str]:
    role, body = _extract_role_prefix(text)
    if role:
        return role, body
    return _guess_role(text, roles), text


def _ensure_actor_prefix(label: str, role: str | None) -> str:
    if not role:
        return label
    head = label[:15].lower()
    if any(
        x in head
        for x in ["клиент", "оператор", "менедж", "юрист", "бухгалтер", "админист", "руковод"]
    ):
        return label
    return f"{role} {label}".strip()


def parse_process_text(inp: ProcessInput) -> ProcessSpec:
    """Deterministic parsing: split by arrows and newlines, build a linear skeleton.

    If the text contains explicit condition markers ("если"), we add a simple
    explicit branch with yes/no outcomes and mark that as an assumption.
    """

    original_text = inp.process_text.replace("\r\n", "\n").strip()
    text, appended_exception_lines = _split_process_and_exception_lines(original_text)
    base_segments = _build_segments(text)
    segments: list[tuple[str, int, int]] = []
    for chunk, start, end in base_segments:
        segments.extend(_split_multiactor_segments(chunk, start, end))
    assumptions: list[str] = []

    roles = list(dict.fromkeys(inp.roles))  # preserve order, unique
    parsed: list[ParsedStep] = []
    for idx, (p, start, end) in enumerate(segments, start=1):
        prefixed_role, body = _extract_role_prefix(p)
        role = prefixed_role or _guess_role(body, roles)
        if prefixed_role and prefixed_role not in roles:
            roles.append(prefixed_role)
        source = SourceRef(
            source_id=f"S{idx:03d}",
            anchor=f"Абзац/сегмент {idx}",
            quote=p[:220],
            text_start=start,
            text_end=end,
        )
        parsed.append(ParsedStep(label=_normalize_label(body), role=role, raw=body, source=source))

    # Ensure at least one step
    if not parsed:
        parsed = [
            ParsedStep(
                label="Описание процесса отсутствует",
                role=None,
                raw="",
                source=SourceRef(source_id="S000", anchor="Сегмент 0", quote=""),
            )
        ]

    nodes: list[ProcessNode] = []
    edges: list[ProcessEdge] = []

    start_id = "N_START"
    end_id = "N_END"
    nodes.append(ProcessNode(id=start_id, type=NodeType.start, label="Start", role=None))
    prev_ids: list[str] = [start_id]

    # Build nodes. Keep explicit branching if condition markers are present.
    for idx, step in enumerate(parsed, start=1):
        parsed_conditional = _parse_if_then_else(step.raw)
        if parsed_conditional is not None:
            cond_text, yes_label, no_label = parsed_conditional
            yes_role, yes_body = _extract_leading_actor_or_guess(yes_label, roles)
            no_role, no_body = _extract_leading_actor_or_guess(no_label, roles)
            gw_role = yes_role or no_role or step.role
            yes_body = _ensure_actor_prefix(yes_body, yes_role or gw_role)
            no_body = _ensure_actor_prefix(no_body, no_role or gw_role)
            gw_id = f"G{idx:03d}"
            nodes.append(
                ProcessNode(
                    id=gw_id,
                    type=NodeType.gateway,
                    label=f"Если {cond_text}?",
                    role=gw_role,
                    sources=[step.source],
                )
            )
            for pid in prev_ids:
                edges.append(
                    ProcessEdge(
                        id=f"E{uuid.uuid4().hex[:10]}",
                        source=pid,
                        target=gw_id,
                        condition=None,
                        sources=[step.source],
                    )
                )
            yes_id = f"N{idx:03d}A"
            no_id = f"N{idx:03d}B"
            nodes.append(
                ProcessNode(
                    id=yes_id,
                    type=NodeType.task,
                    label=yes_body,
                    role=yes_role or gw_role,
                    sources=[step.source],
                )
            )
            nodes.append(
                ProcessNode(
                    id=no_id,
                    type=NodeType.task,
                    label=no_body,
                    role=no_role or gw_role,
                    sources=[step.source],
                )
            )
            edges.append(
                ProcessEdge(
                    id=f"E{uuid.uuid4().hex[:10]}",
                    source=gw_id,
                    target=yes_id,
                    condition=f"Да: {cond_text}",
                    sources=[step.source],
                )
            )
            no_inverted = _invert_condition_text(cond_text)
            edges.append(
                ProcessEdge(
                    id=f"E{uuid.uuid4().hex[:10]}",
                    source=gw_id,
                    target=no_id,
                    condition=f"Нет: {no_inverted}" if no_inverted else "Нет: иначе",
                    sources=[step.source],
                )
            )
            next_prev: list[str] = []
            for branch_id, branch_label in [(yes_id, yes_body), (no_id, no_body)]:
                if _is_terminal(branch_label):
                    edges.append(
                        ProcessEdge(
                            id=f"E{uuid.uuid4().hex[:10]}",
                            source=branch_id,
                            target=end_id,
                            condition=None,
                            sources=[step.source],
                        )
                    )
                else:
                    next_prev.append(branch_id)
            prev_ids = next_prev
            continue

        # Plain mentions of "если" without explicit "то ... иначе ..." stay as a task in deterministic mode.
        # This avoids creating fake branch placeholders for phrases like "если нужно".

        node_id = f"N{idx:03d}"
        ntype = NodeType.task
        label = step.label
        nodes.append(
            ProcessNode(id=node_id, type=ntype, label=label, role=step.role, sources=[step.source])
        )
        for pid in prev_ids:
            edges.append(
                ProcessEdge(
                    id=f"E{uuid.uuid4().hex[:10]}",
                    source=pid,
                    target=node_id,
                    condition=None,
                    sources=[step.source],
                )
            )
        prev_ids = [node_id]

    nodes.append(ProcessNode(id=end_id, type=NodeType.end, label="End", role=None))
    for pid in prev_ids:
        if pid == end_id:
            continue
        edges.append(ProcessEdge(id=f"E{uuid.uuid4().hex[:10]}", source=pid, target=end_id))

    # roles inferred + user roles
    inferred_roles = [n.role for n in nodes if n.role]
    all_roles = list(dict.fromkeys(roles + [r for r in inferred_roles if r]))
    exceptions = list(dict.fromkeys(_extract_exceptions(text) + appended_exception_lines))[:7]
    return ProcessSpec(
        name=inp.process_name or "Process",
        start_node_id=start_id,
        end_node_id=end_id,
        roles=all_roles,
        nodes=nodes,
        edges=edges,
        inputs=[],
        outputs=[],
        rules=[],
        exceptions=exceptions,
        sla=[f"SLA: {inp.sla_hours}h" for _ in [0] if inp.sla_hours is not None],
        assumptions=assumptions,
    )
