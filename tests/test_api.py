from processmap_agent.api.main import analyze_endpoint, healthz
from processmap_agent.domain.models import ProcessInput


def test_healthz() -> None:
    data = healthz()
    assert data["status"] == "ok"


def test_analyze_endpoint() -> None:
    res = analyze_endpoint(
        ProcessInput(
            process_text="Клиент оставляет заявку -> менеджер готовит КП -> клиент оплачивает",
            desired_formats=["mermaid"],
        )
    )
    payload = res.model_dump(mode="json")
    assert "process_spec" in payload
    assert "process_spec_md" in payload
    assert "automation_backlog_md" in payload
    assert "run_trace" in payload
