-- BigQuery sink for agent traces (mirrors the Langfuse/JSONL record schema
-- emitted by trial_activation.observability). Load with:
--   bq load --source_format=NEWLINE_DELIMITED_JSON \
--     agent_observability.traces traces.jsonl
CREATE SCHEMA IF NOT EXISTS agent_observability;

CREATE TABLE IF NOT EXISTS agent_observability.traces (
  trace_id STRING NOT NULL,
  name STRING,
  total_latency_ms FLOAT64,
  sink STRING,
  scores STRUCT<grounding_rate FLOAT64, task_count FLOAT64>,
  metadata JSON,
  spans ARRAY<STRUCT<
    name STRING,
    latency_ms FLOAT64,
    input JSON,
    output JSON,
    metadata JSON
  >>,
  ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
)
PARTITION BY DATE(ingested_at)
CLUSTER BY name;

-- Example: daily grounding quality by study
-- SELECT DATE(ingested_at) AS day, AVG(scores.grounding_rate) AS avg_grounding,
--        COUNT(*) AS runs
-- FROM agent_observability.traces
-- GROUP BY day ORDER BY day DESC;
