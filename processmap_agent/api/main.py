from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from processmap_agent.adapters.storage.sqlite import SQLiteStorage
from processmap_agent.application.pipeline import analyze
from processmap_agent.config import settings
from processmap_agent.domain.models import AnalysisResult, ProcessInput

app = FastAPI(title="ProcessMap Agent", version="0.1.0")

storage = SQLiteStorage(settings.sqlite_path)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/analyze", response_model=AnalysisResult)
def analyze_endpoint(inp: ProcessInput) -> AnalysisResult:
    return analyze(inp)


@app.post("/v1/tasks")
def create_task_endpoint(inp: ProcessInput) -> JSONResponse:
    task = storage.create_task(
        inp.process_text, inp.roles, meta={"goal": inp.goal, "tools": inp.tools}
    )
    run = storage.create_run(task.id, version="v1", status="ok")
    result = analyze(inp)

    storage.add_artifact(run.id, "analysis_result", result.model_dump(mode="json"))
    return JSONResponse(
        {"task_id": task.id, "run_id": run.id, "result": result.model_dump(mode="json")}
    )


@app.get("/v1/tasks/{task_id}")
def get_task_endpoint(task_id: str) -> JSONResponse:
    bundle = storage.get_latest_task_bundle(task_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Task not found")
    return JSONResponse(bundle)
