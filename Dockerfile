FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY processmap_agent ./processmap_agent
COPY scripts ./scripts

RUN pip install -U pip && pip install -e .

EXPOSE 8000
CMD ["uvicorn", "processmap_agent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
