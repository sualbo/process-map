.PHONY: install test lint typecheck run-api run-bot run-cli export eval demo-db

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . --fix
	ruff format .

typecheck:
	mypy processmap_agent

run-api:
	uvicorn processmap_agent.api.main:app --reload --host 0.0.0.0 --port 8000

run-bot:
	python -m processmap_agent.telegram.bot

run-cli:
	python -m processmap_agent.cli_export $(ARGS)

export: run-cli

eval:
	python -m processmap_agent.evals.run_evals

demo-db:
	python scripts/bootstrap_demo_data.py
