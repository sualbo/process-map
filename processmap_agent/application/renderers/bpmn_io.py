from __future__ import annotations

from typing import Any

from processmap_agent.domain.models import ProcessSpec


def render_bpmn_io_model(spec: ProcessSpec) -> dict[str, Any]:
    """A minimal JSON model for frontends that want to render in bpmn.io-like tools.

    This is NOT BPMN 2.0 XML. It's a simplified graph model:
    - lanes: roles
    - nodes: id/type/label/role
    - edges: source/target/condition
    """
    lanes = [{"id": f"lane:{r}", "label": r} for r in (spec.roles or ["Process"])]
    nodes = [
        {
            "id": n.id,
            "type": n.type.value,
            "label": n.label,
            "lane": f"lane:{n.role}" if n.role else None,
        }
        for n in spec.nodes
    ]
    edges = [
        {"id": e.id, "source": e.source, "target": e.target, "condition": e.condition}
        for e in spec.edges
    ]
    return {"lanes": lanes, "nodes": nodes, "edges": edges}
