from __future__ import annotations

import re
from collections import defaultdict, deque

from processmap_agent.domain.models import ProcessSpec, ValidationIssue, ValidationReport

_TERMINAL_RE = re.compile(r"\b(отказ|закрыть|заверш|конец|end)\b", re.I)
_ARROW_RE = re.compile(r"(->|→|⇒|➜)")


def validate_spec(spec: ProcessSpec) -> ValidationReport:
    issues: list[ValidationIssue] = []
    checks: dict[str, bool] = {}

    node_ids = {n.id for n in spec.nodes}
    if spec.start_node_id not in node_ids:
        issues.append(
            ValidationIssue(severity="error", code="START_MISSING", message="Start node missing")
        )
    if spec.end_node_id not in node_ids:
        issues.append(
            ValidationIssue(severity="error", code="END_MISSING", message="End node missing")
        )
    checks["has_start"] = spec.start_node_id in node_ids
    checks["has_end"] = spec.end_node_id in node_ids

    # Edge endpoints exist
    for e in spec.edges:
        if e.source not in node_ids or e.target not in node_ids:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="EDGE_ENDPOINT_MISSING",
                    message=f"Edge {e.id} has missing endpoint(s)",
                )
            )
    checks["edge_endpoints_exist"] = not any(i.code == "EDGE_ENDPOINT_MISSING" for i in issues)

    # Reachability from start
    adj: dict[str, list[str]] = defaultdict(list)
    for e in spec.edges:
        adj[e.source].append(e.target)

    reachable: set[str] = set()
    q: deque[str] = deque([spec.start_node_id])
    while q:
        cur = q.popleft()
        if cur in reachable:
            continue
        reachable.add(cur)
        for nxt in adj.get(cur, []):
            q.append(nxt)

    for n in spec.nodes:
        if n.id not in reachable:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="UNREACHABLE_NODE",
                    message=f"Node {n.id} ({n.label}) is unreachable from Start",
                )
            )

    if spec.end_node_id not in reachable:
        issues.append(
            ValidationIssue(
                severity="error",
                code="END_UNREACHABLE",
                message="End is unreachable from Start",
            )
        )
    checks["end_reachable"] = spec.end_node_id in reachable

    # Role coverage (if roles provided)
    role_missing = 0
    if spec.roles:
        for n in spec.nodes:
            if n.type.value in ("task",) and not n.role:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="ROLE_MISSING",
                        message=f"Task {n.id} ({n.label}) has no role assigned",
                    )
                )
                role_missing += 1
    checks["all_tasks_have_role"] = role_missing == 0

    checks["node_count_10_35"] = 10 <= len(spec.nodes) <= 35
    if not checks["node_count_10_35"]:
        issues.append(
            ValidationIssue(
                severity="info",
                code="NODE_COUNT_RANGE",
                message=f"Workshop target is 10-35 nodes, got {len(spec.nodes)}",
            )
        )

    # Gateways should have explicit >=2 outcomes.
    gateways = [n for n in spec.nodes if n.type.value == "gateway"]
    explicit_branches_ok = True
    for g in gateways:
        outgoing = [e for e in spec.edges if e.source == g.id]
        if len(outgoing) < 2:
            explicit_branches_ok = False
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="GATEWAY_OUTCOMES",
                    message=f"Gateway {g.id} should have at least 2 outcomes",
                )
            )
        if len(outgoing) >= 2:
            conds = [((e.condition or "").strip().lower()) for e in outgoing]
            conds_nonempty = [c for c in conds if c]
            if len(conds_nonempty) >= 2 and len(set(conds_nonempty)) < len(conds_nonempty):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="DUP_GATE_COND",
                        message=f"Gateway {g.id} has duplicate outgoing conditions",
                    )
                )
    checks["gateways_have_2plus_outcomes"] = explicit_branches_ok

    end_id = spec.end_node_id
    for n in spec.nodes:
        if n.type.value != "task":
            continue
        if not _TERMINAL_RE.search(n.label):
            continue
        outgoing = [e for e in spec.edges if e.source == n.id]
        if any(e.target != end_id for e in outgoing):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="TERMINAL_BRANCH_CONTINUES",
                    message=f"Terminal-like node {n.id} ({n.label}) continues to non-End node",
                )
            )

    if any(_ARROW_RE.search(x) for x in spec.exceptions):
        issues.append(
            ValidationIssue(
                severity="warning",
                code="EXCEPTIONS_IN_STEPS",
                message="Exceptions list contains arrow-chain process text",
            )
        )
    for n in spec.nodes:
        if n.type.value != "task":
            continue
        if bool(getattr(n, "meta", {}) and n.meta.get("support_shadow")):
            continue
        if not _TERMINAL_RE.search(n.label) and not re.search(
            r"(ошиб|просроч|возврат|жалоб|претенз|эскалац|отказ)", n.label, re.I
        ):
            continue
        incoming_sources = [e.source for e in spec.edges if e.target == n.id]
        incoming_from_gateway = any(
            src == g.id for src in incoming_sources for g in spec.nodes if g.type.value == "gateway"
        )
        if not incoming_from_gateway and not _TERMINAL_RE.search(n.label):
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="EXCEPTIONS_IN_STEPS",
                    message=f"Exception-like task appears in main flow: {n.id} ({n.label})",
                )
            )
            break

    checks["exceptions_3_7"] = 3 <= len(spec.exceptions) <= 7
    if not checks["exceptions_3_7"]:
        issues.append(
            ValidationIssue(
                severity="info",
                code="EXCEPTIONS_RANGE",
                message=f"Workshop target is 3-7 exceptions, got {len(spec.exceptions)}",
            )
        )

    return ValidationReport(issues=issues, checks=checks)
