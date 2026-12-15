# Trial Activation Agent

A LangGraph agent that turns clinical-trial protocol documents into a
citation-grounded, owner-assigned **site-activation checklist** — the
protocol-to-first-patient workflow that decides how fast a trial starts
enrolling. Built for the way clinical operations actually work: every task
must trace back to a source passage, weak grounding routes to a human
reviewer instead of shipping, and every run is observable end to end.

All protocol documents in this repository are **synthetic** (fictional study
SYN-2041). No real patient, sponsor, or site data is included.

## Architecture

```
                ┌──────────── LangGraph agent ────────────┐
  query ──────► │ plan ─► retrieve ─► extract ─► verify ──┼─► finalize ─► checklist
                │  ▲          ▲            │          │   │       │
                │  │          └── retry ───┘          ▼   │       ▼
                │  PHI scan   (broaden query)   grounding │  human review
                └─────────────────────────────────────────┘  queue
   retrieve:  BM25 + TF-IDF vector search → RRF fusion → reranking
              (Vertex AI embeddings + Ranking API slot in on GCP)
   extract:   validated structured tasks (pydantic) — local deterministic
              extractor offline, Gemini on Vertex AI when GCP_PROJECT is set
   verify:    every task must cite a chunk that supports it, or it is dropped
   observe:   Langfuse traces + scores, local JSONL fallback, BigQuery sink
   expose:    MCP server (search_protocol, build_checklist, record_review)
```

### How the pieces interact

- **Retrieval / RAG** — `retrieval.py` runs BM25 and TF-IDF vector search in
  parallel, fuses them with reciprocal-rank fusion, then reranks with a
  coverage/phrase/heading scorer. On GCP, `VertexEmbedder` swaps in Vertex AI
  `text-embedding-005` behind the same interface.
- **Structured extraction** — `extraction.py` converts obligation sentences
  into pydantic-validated `ActivationTask` records (task, owner, due timeline
  exactly as stated, citations, confidence). The Vertex backend constrains
  Gemini to JSON and validates with the same models, falling back to the
  local extractor on any validation failure.
- **Agency** — `agent.py` is a LangGraph `StateGraph`: plan (with PHI
  screening) → retrieve → extract → verify grounding → conditional retry with
  a broadened query → finalize. The agent checks its own output before
  presenting it.
- **Evaluation** — `evals/` holds a labeled query set; `run_evals.py` scores
  recall@5, term coverage, grounding rate, and task count against enforced
  thresholds (recall@5 ≥ 0.85, grounding ≥ 0.8). The same gate runs in
  `cloudbuild.yaml`, so a quality regression fails the build.
- **Safety** — `guardrails.py` blocks requests containing PHI-shaped content
  and drops any extracted task whose citations do not support it. Ungrounded
  claims are never presented as fact.
- **Human-in-the-loop** — checklists below the grounding threshold or with
  low-confidence tasks are enqueued in `review.py`; reviewer decisions
  (approved / rejected / edited) are captured for folding back into evals.
- **Observability** — `observability.py` emits one Langfuse trace per run
  with a span per graph node (latency, backend, ranks) and quality scores
  (grounding rate, task count). Without Langfuse keys it writes identical
  JSONL records that `deploy/bigquery_traces.sql` ingests into BigQuery.

## Quick start (offline, no API keys)

```bash
pip install -e ".[dev]"
python -m pytest -q
python evals/run_evals.py
trial-activation --data-dir data/protocol_docs
```

## MCP server

```bash
trial-activation-mcp --data-dir data/protocol_docs
```

Tools: `search_protocol`, `build_checklist`, `record_review`,
`pending_reviews` — usable from Claude Code or any MCP client.

## Google Cloud deployment

```bash
PROJECT_ID=my-project ./deploy/deploy.sh
```

This enables the required APIs, builds via Cloud Build (tests + eval gate
first), deploys to **Cloud Run**, and creates the **BigQuery** trace table.
With `GCP_PROJECT` set, extraction runs on **Vertex AI Gemini**; Langfuse
keys are read from Secret Manager (see `deploy/cloud-run-service.yaml`).
The service account needs `roles/aiplatform.user` and
`roles/bigquery.dataEditor` on the trace dataset.

## Configuration

| Variable | Purpose |
|---|---|
| `GCP_PROJECT` / `GCP_LOCATION` | Enables Vertex AI extraction + embeddings |
| `VERTEX_MODEL` | Gemini model (default `gemini-2.0-flash-001`) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Enables Langfuse tracing |
| `BIGQUERY_TRACE_TABLE` | Trace sink table |
| `GROUNDING_THRESHOLD` | Review-routing threshold (default 0.8) |

## Repository layout

```
src/trial_activation/   agent, retrieval, extraction, guardrails,
                        observability, review queue, MCP server, CLI
data/protocol_docs/     synthetic protocol corpus (SYN-2041)
evals/                  labeled dataset + threshold-enforced eval harness
tests/                  retrieval, agent, guardrails, MCP, eval gates
deploy/                 Cloud Run service, BigQuery DDL, deploy script
cloudbuild.yaml         CI/CD with eval gate before deploy
```
