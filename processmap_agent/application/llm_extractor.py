from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from processmap_agent.adapters.llm.base import LLMClient, ProcessExtractionRequest
from processmap_agent.application.parser import _build_segments, parse_process_text
from processmap_agent.application.validator import validate_spec
from processmap_agent.domain.models import (
    NodeType,
    ProcessEdge,
    ProcessInput,
    ProcessNode,
    ProcessSpec,
    SourceRef,
)


@dataclass(frozen=True)
class LLMSegment:
    seg_id: str
    text: str
    start: int
    end: int


def build_numbered_segments(text: str) -> list[LLMSegment]:
    out: list[LLMSegment] = []
    for idx, (chunk, start, end) in enumerate(_build_segments(text), start=1):
        out.append(LLMSegment(seg_id=f"S{idx:03d}", text=chunk, start=start, end=end))
    return out


def extract_process_with_llm(
    *,
    llm_client: LLMClient,
    base_process_text: str,
    user_answers_text: str | None = None,
    roles_hint: list[str] | None = None,
    sla_hours: int | None = None,
    process_name: str | None = None,
) -> ProcessSpec:
    segments = build_numbered_segments(base_process_text)
    req = ProcessExtractionRequest(
        base_process_text=base_process_text,
        segments=[{"id": s.seg_id, "text": s.text} for s in segments],
        user_answers_text=user_answers_text,
        roles_hint=roles_hint,
        sla_hours=sla_hours,
    )
    seg_map = {s.seg_id: s for s in segments}
    try:
        payload = llm_client.extract_process_json(req)
        spec = llm_json_to_process_spec(
            payload=payload,
            base_process_text=base_process_text,
            seg_map=seg_map,
            process_name_hint=process_name,
        )
        validation = validate_spec(spec)
        critical_codes = {"END_UNREACHABLE", "EDGE_ENDPOINT_MISSING"}
        if any(i.code in critical_codes and i.severity == "error" for i in validation.issues):
            raise ValueError("LLM output failed critical validation")
        return spec
    except Exception:
        fb = parse_process_text(
            ProcessInput(
                process_text=base_process_text,
                roles=roles_hint or [],
                process_name=process_name,
                sla_hours=sla_hours,
            )
        )
        fb.assumptions.append("LLM parse failed, fallback to deterministic parser.")
        return fb


def llm_json_to_process_spec(
    *,
    payload: dict[str, Any],
    base_process_text: str,
    seg_map: dict[str, LLMSegment],
    process_name_hint: str | None = None,
) -> ProcessSpec:
    raw_nodes = payload.get("nodes", [])
    raw_edges = payload.get("edges", [])
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        raise ValueError("Invalid LLM payload: nodes/edges must be arrays")

    key_to_id: dict[str, str] = {}
    task_idx = 0
    gw_idx = 0
    for n in raw_nodes:
        if not isinstance(n, dict):
            continue
        key = str(n.get("key", ""))
        ntype = str(n.get("type", "task"))
        if key in {"start", "n_start"} or ntype == "start":
            key_to_id[key] = "N_START"
        elif key in {"end", "n_end"} or ntype == "end":
            key_to_id[key] = "N_END"
        elif ntype == "gateway":
            gw_idx += 1
            key_to_id[key] = f"G{gw_idx:03d}"
        else:
            task_idx += 1
            key_to_id[key] = f"N{task_idx:03d}"

    def refs(seg_ids: Any) -> list[SourceRef]:
        out: list[SourceRef] = []
        if not isinstance(seg_ids, list):
            return out
        for sid in seg_ids:
            seg = seg_map.get(str(sid))
            if not seg:
                continue
            out.append(
                SourceRef(
                    source_id=seg.seg_id,
                    anchor=f"Сегмент {seg.seg_id}",
                    quote=seg.text[:220],
                    text_start=seg.start,
                    text_end=seg.end,
                )
            )
        return out

    nodes: list[ProcessNode] = []
    for n in raw_nodes:
        if not isinstance(n, dict):
            continue
        key = str(n.get("key", ""))
        if key not in key_to_id:
            continue
        ntype_str = str(n.get("type", "task"))
        try:
            ntype = NodeType(ntype_str)
        except ValueError:
            ntype = NodeType.task
        nodes.append(
            ProcessNode(
                id=key_to_id[key],
                type=ntype,
                label=str(n.get("label", "")) or ("Start" if ntype == NodeType.start else "End"),
                role=(None if n.get("role") in (None, "") else str(n.get("role"))),
                sources=refs(n.get("source_segments")),
            )
        )

    edges: list[ProcessEdge] = []
    edge_idx = 0
    for e in raw_edges:
        if not isinstance(e, dict):
            continue
        src_key = str(e.get("source", ""))
        tgt_key = str(e.get("target", ""))
        if src_key not in key_to_id or tgt_key not in key_to_id:
            continue
        edge_idx += 1
        edges.append(
            ProcessEdge(
                id=f"E{edge_idx:03d}",
                source=key_to_id[src_key],
                target=key_to_id[tgt_key],
                condition=(None if e.get("condition") is None else str(e.get("condition"))),
                sources=refs(e.get("source_segments")),
            )
        )

    start_id = "N_START"
    end_id = "N_END"
    if not any(n.id == start_id for n in nodes):
        nodes.insert(0, ProcessNode(id=start_id, type=NodeType.start, label="Start"))
    if not any(n.id == end_id for n in nodes):
        nodes.append(ProcessNode(id=end_id, type=NodeType.end, label="End"))

    return ProcessSpec(
        name=str(payload.get("process_name") or process_name_hint or "Process"),
        start_node_id=start_id,
        end_node_id=end_id,
        roles=[str(x) for x in payload.get("roles", []) if str(x).strip()],
        nodes=nodes,
        edges=edges,
        inputs=[str(x) for x in payload.get("inputs", []) if str(x).strip()],
        outputs=[str(x) for x in payload.get("outputs", []) if str(x).strip()],
        rules=[str(x) for x in payload.get("rules", []) if str(x).strip()],
        exceptions=[str(x) for x in payload.get("exceptions", []) if str(x).strip()],
        sla=[str(x) for x in payload.get("sla", []) if str(x).strip()],
        assumptions=[str(x) for x in payload.get("assumptions", []) if str(x).strip()],
    )
