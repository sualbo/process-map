# User Guide

## Telegram interactive mode

The bot works in iterative mode:

1. First message = base process description.
2. Bot returns TL;DR + Mermaid + clarifying questions.
3. Next messages are treated as answers/clarifications (roles, branch outcomes, SLA, rules), not a new process.
4. Bot regenerates the diagram for the original process and asks only remaining critical questions.

Commands:
- `/reset` — reset current chat session and start over
- `/done` — stop asking clarification questions for current session
- `/export` — save artifacts to `.data/artifacts/<run_id>/` and send files to Telegram chat
- `/help` — short usage help

Notes:
- If `LLM_PROVIDER=openai` and `OPENAI_API_KEY` is set, pipeline uses LLM extraction with structured JSON.
- If LLM is disabled/unavailable, bot falls back to deterministic parser and still keeps dialog state.

## CLI export

One command creates one analysis run and writes artifacts into:
`.data/artifacts/<run_id>/`

Supported artifacts:
- `process_spec.md`
- `diagram.mmd`
- `automation_backlog.md`
- `clarifying_questions.md`
- `run_trace.jsonl` (1 line = 1 run trace JSON object)

Notes:
- By default export writes only text Mermaid (`diagram.mmd`).
- PNG/SVG rendering is not performed during normal `/export` to avoid slowing down bot responses.

Run with inline text:

```bash
make run-cli ARGS='--text "Клиент оставляет заявку -> менеджер готовит КП -> клиент оплачивает" --process-name "Продажи"'
```

Run from file:

```bash
make run-cli ARGS='--input ./process.txt --process-name "Сервис" --goal "Сократить SLA" --out ./.data/artifacts'
```

Direct command (without Makefile):

```bash
python -m processmap_agent.cli_export --input ./process.md --out ./.data/artifacts
```
