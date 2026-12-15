FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY evals ./evals

RUN pip install --no-cache-dir ".[gcp,observability]"

# Cloud Run injects PORT; the MCP server runs over stdio locally and the
# HTTP health endpoint is provided by the platform sidecar pattern in
# deploy/cloud-run-service.yaml.
ENV PYTHONUNBUFFERED=1 \
    TRACE_LOG_PATH=/tmp/traces.jsonl \
    REVIEW_QUEUE_PATH=/tmp/review_queue.jsonl

CMD ["trial-activation", "--data-dir", "data/protocol_docs"]
