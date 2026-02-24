from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl


class NodeType(StrEnum):
    start = "start"
    task = "task"
    gateway = "gateway"
    end = "end"


class EdgeType(StrEnum):
    sequence = "sequence"


class SourceRef(BaseModel):
    source_id: str
    anchor: str
    quote: str
    text_start: int | None = None
    text_end: int | None = None


class ProcessNode(BaseModel):
    id: str
    type: NodeType
    label: str
    role: str | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class ProcessEdge(BaseModel):
    id: str
    type: EdgeType = EdgeType.sequence
    source: str
    target: str
    condition: str | None = None
    style: Literal["solid", "dashed"] = "solid"
    sources: list[SourceRef] = Field(default_factory=list)


class ProcessSpec(BaseModel):
    name: str = "Process"
    start_node_id: str
    end_node_id: str
    roles: list[str] = Field(default_factory=list)
    nodes: list[ProcessNode]
    edges: list[ProcessEdge]
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    sla: list[str] = Field(default_factory=list)
    priority_rules: list[str] = Field(default_factory=list)
    critical_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class MermaidDiagram(BaseModel):
    type: Literal["mermaid"] = "mermaid"
    code: str


class BpmnIoModel(BaseModel):
    type: Literal["bpmn_io"] = "bpmn_io"
    model: dict[str, Any]


class AutomationOpportunity(BaseModel):
    id: str | None = None
    related_step_ids: list[str] = Field(default_factory=list)
    opportunity: str
    what_to_automate: str | None = None
    benefit: str
    prerequisites: list[str] = Field(default_factory=list)
    complexity: Literal["S", "M", "L"] = "M"
    risks: list[str] = Field(default_factory=list)
    category: str = "general"
    justification: list[str] = Field(default_factory=list)
    impact: int = Field(default=3, ge=1, le=5)
    effort: int = Field(default=3, ge=1, le=5)
    priority: Literal["high", "medium", "low"] = "medium"
    priority_reason: str | None = None


class ClarifyingQuestion(BaseModel):
    question: str
    rationale: str | None = None
    priority: Literal["low", "medium", "high"] = "medium"
    critical: bool = False


class ValidationIssue(BaseModel):
    severity: Literal["info", "warning", "error"]
    code: str
    message: str


class ValidationReport(BaseModel):
    issues: list[ValidationIssue] = Field(default_factory=list)
    checks: dict[str, bool] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)


def _default_desired_formats() -> list[Literal["mermaid", "bpmn_io"]]:
    return ["mermaid"]


class ProcessInput(BaseModel):
    process_text: str = Field(min_length=1)
    roles: list[str] = Field(default_factory=list)
    goal: str | None = None
    desired_formats: list[Literal["mermaid", "bpmn_io"]] = Field(
        default_factory=_default_desired_formats
    )
    process_name: str | None = None
    tools: list[str] = Field(default_factory=list)
    sla_hours: int | None = None
    source_url: HttpUrl | None = None


class AnalysisResult(BaseModel):
    version: str = "v1"
    tldr: str
    process_spec: ProcessSpec
    diagrams: list[MermaidDiagram | BpmnIoModel]
    automation_opportunities: list[AutomationOpportunity]
    clarifying_questions: list[ClarifyingQuestion]
    validation_report: ValidationReport
    assumptions: list[str] = Field(default_factory=list)
    process_spec_md: str = ""
    automation_backlog_md: str = ""
    clarifying_questions_md: str = ""
    timings_ms: dict[str, int] = Field(default_factory=dict)
    run_trace: dict[str, Any] = Field(default_factory=dict)
