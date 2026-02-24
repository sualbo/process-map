# Quality Gates (Non-negotiable)

- Lint: ruff (check + format)
- Types: mypy strict
- Tests: pytest
- Evals: scenario suite
- Contracts: JSON schema + OpenAPI kept in sync
- Security: no hardcoded secrets, basic STRIDE-lite review
