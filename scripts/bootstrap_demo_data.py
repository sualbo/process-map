# ruff: noqa: E402
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

from processmap_agent.adapters.storage.sqlite import SQLiteStorage
from processmap_agent.application.pipeline import analyze
from processmap_agent.config import settings
from processmap_agent.domain.models import ProcessInput


def main() -> None:
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = data_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    storage = SQLiteStorage(settings.sqlite_path)

    text = (
        "Клиент оставляет заявку → менеджер звонит → фиксирует данные в CRM → "
        "отправляет КП → клиент оплачивает → бухгалтерия подтверждает оплату"
    )
    inp = ProcessInput(
        process_text=text,
        roles=["Клиент", "Менеджер", "Бухгалтерия"],
        desired_formats=["mermaid", "bpmn_io"],
        process_name="Обработка заявки",
        sla_hours=2,
        tools=["Telegram", "CRM"],
    )
    task = storage.create_task(
        inp.process_text, inp.roles, meta={"goal": inp.goal, "tools": inp.tools}
    )
    run = storage.create_run(task.id, version="v1", status="ok")
    result = analyze(inp).model_dump(mode="json")
    storage.add_artifact(run.id, "analysis_result", result)

    # Also write files into .data/artifacts for demo
    (artifacts_dir / f"{task.id}_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    mermaid = next((d.get("code") for d in result["diagrams"] if d.get("type") == "mermaid"), "")
    (artifacts_dir / f"{task.id}.mmd").write_text(mermaid, encoding="utf-8")

    print(f"Demo data created: task_id={task.id}, db={settings.sqlite_path}")


if __name__ == "__main__":
    main()
