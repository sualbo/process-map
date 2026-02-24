# Interfaces

Core function:

- `processmap_agent.application.pipeline.analyze(ProcessInput) -> AnalysisResult`

Storage:

- `SQLiteStorage.create_task(...)`
- `SQLiteStorage.create_run(...)`
- `SQLiteStorage.add_artifact(...)`
- `SQLiteStorage.get_latest_task_bundle(task_id)`
