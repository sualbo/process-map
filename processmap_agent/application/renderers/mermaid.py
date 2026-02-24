from __future__ import annotations

from processmap_agent.domain.models import ProcessSpec


def render_mermaid(spec: ProcessSpec) -> str:
    lines: list[str] = []
    lines.append("flowchart TD")
    # Optionally group by role
    role_groups: dict[str, list[str]] = {}
    for n in spec.nodes:
        if n.role:
            role_groups.setdefault(n.role, []).append(n.id)

    # Declare nodes
    for n in spec.nodes:
        if n.type.value == "start" or n.type.value == "end":
            lines.append(f'    {n.id}(["{n.label}"])')
        elif n.type.value == "gateway":
            lines.append(f'    {n.id}{{"{n.label}"}}')
        else:
            lines.append(f'    {n.id}["{n.label}"]')

    # Edges
    for e in spec.edges:
        cond = f"|{e.condition}|" if e.condition else ""
        arrow = "-.->" if getattr(e, "style", "solid") == "dashed" else "-->"
        lines.append(f"    {e.source} {arrow}{cond} {e.target}")

    # Role subgraphs (optional; kept last to not break rendering)
    if spec.roles:
        lines.append("")
        for role in spec.roles:
            ids = role_groups.get(role, [])
            if not ids:
                continue
            lines.append(f'    subgraph "{role}"')
            for nid in ids:
                lines.append(f"        {nid}")
            lines.append("    end")

    return "\n".join(lines) + "\n"
