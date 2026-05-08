# RAGedy_Ann

An enterprise knowledge-management RAG system: a planner-driven LangGraph agent over a hybrid (dense + lexical) Qdrant index, fed by a multi-format document ingestion pipeline and a live Google Drive sync worker, exposed to end users through an OpenAI-compatible LiteLLM gateway and Open WebUI.

> **Traction:** RAGedy_Ann has reached **$28,800 ARR** in production deployments across pilot enterprise customers.

---

## Table of contents

1. [What this is](#what-this-is)
2. [System architecture](#system-architecture)
3. [Repository layout](#repository-layout)
4. [Quick start](#quick-start)
5. [Configuration](#configuration)
6. [Ingestion pipelines](#ingestion-pipelines)
7. [Runtime: the RAG agent](#runtime-the-rag-agent)
8. [Methodology and design decisions](#methodology-and-design-decisions)
9. [Endpoints](#endpoints)
10. [Evaluation and findings](#evaluation-and-findings)
11. [Development workflow](#development-workflow)
12. [Further documentation](#further-documentation)

---

## What this is

RAGedy_Ann is a self-hostable retrieval-augmented chat system targeted at enterprises in the finance / consulting vertical, built by engineers from Texas Instruments & the Murugappa Group. It answers questions over a private corpus — policies, decks, PDFs, design docs, internal Drive folders — with grounded citations.

The whole stack runs from a single root `compose.yaml`. Documents land in Qdrant Cloud through one of two ingestion paths, the LangGraph agent retrieves and synthesises an answer, and Open WebUI is the chat surface that users see.

Design priorities, in order:

1. **Grounding.** Every answer must trace back to retrieved chunks. The planner is explicitly instructed to retrieve before answering anything that could plausibly be in the corpus.
2. **Hybrid retrieval.** Dense semantics catches paraphrase; BM25 sparse catches exact names, IDs, and acronyms. Reciprocal rank fusion combines both.
3. **Operational simplicity.** One `.env`, one `docker compose up`, OpenAI-compatible everywhere so any client (Open WebUI, IDE, custom app) can plug in without code changes.
4. **Provider neutrality at the LLM layer.** LiteLLM proxies Anthropic and OpenRouter behind aliases so models can swap without touching the agent.

Core Team Members:
1. Colden Johnson — AI Automation Engineer, Texas Instruments
2. Krishna Thiagarajan — Forward Deployment Engineer, Murugappa Group

---

## System architecture

```
┌──────────────┐     ┌──────────────┐    ┌───────────────────────────┐
│  Open WebUI  │ ──► │   LiteLLM    │ ──►│  rag-agent (FastAPI)      │
│  (chat UI)   │     │  (gateway,   │    │  OpenAI-compatible        │
│              │     │   spend log) │    │  /v1/chat/completions     │
└──────────────┘     └──────┬───────┘    └────────────┬──────────────┘
                            │                          │
                            │ Anthropic / OpenRouter   │ LangGraph workflow
                            │ (Haiku planner,          │
                            │  Sonnet generator)       ▼
                            │                  ┌────────────────────┐
                            │                  │  retrieve_chunks   │
                            │                  │  tool (hybrid RRF) │
                            │                  └─────────┬──────────┘
                            │                            │
                            │              ┌─────────────┴─────────────┐
                            │              │                           │
                            ▼              ▼                           ▼
                     ┌────────────┐  ┌────────────┐            ┌──────────────┐
                     │  Postgres  │  │   Qdrant   │ ◄───────── │   Cohere     │
                     │ (LiteLLM   │  │   Cloud    │  embeddings│ embed-v4.0   │
                     │  spend DB) │  │  hybrid    │            └──────────────┘
                     └────────────┘  │  collection│                   ▲
                                     └─────┬──────┘                   │
                                           ▲                          │
                       ┌───────────────────┴────────────────────┐    │
                       │                                        │    │
            ┌──────────┴──────────┐                ┌────────────┴────┴─────┐
            │  ingest (one-shot)  │                │  sync (long-running)  │
            │  DOCX / PDF / PPTX  │                │  Google Drive         │
            │  + .txt seed path   │                │  changes feed → queue │
            └──────────┬──────────┘                └───────────┬───────────┘
                       │                                       │
                       ▼                                       ▼
                ┌──────────────┐                     ┌────────────────────┐
                │ Unstructured │                     │  Drive API         │
                │    API       │                     │  (service account) │
                └──────────────┘                     └────────────────────┘
```

A more detailed architecture diagram is provided as Deliverable 1.

---

## Repository layout

```
RAGedy_Ann/
├── compose.yaml                     Canonical runtime stack (db + rag-agent + litellm + open-webui)
├── compose.dev.local.yaml           Local development overrides
├── .env.example                     All runtime configuration in one place — copy to .env
│
├── data/
│   ├── seed/                        Legacy .txt seed documents (+ optional .metadata.json sidecars)
│   └── documents/                   DOCX/PDF/PPTX inputs for the primary ingestion pipeline
│
├── pipelines/
│   └── document-ingestion/          Standalone ingestion stack (its own compose.yaml)
│       ├── compose.yaml             unstructured + ingest + sync containers
│       ├── Dockerfile
│       └── src/document_ingestion/
│           ├── ingest.py            One-shot DOCX/PDF/PPTX runner
│           ├── sync.py              Long-running Drive → Qdrant worker
│           ├── chunking.py          Document-type-aware chunking
│           ├── processing.py        Shared helpers (hashing, point building)
│           ├── unstructured_api.py  Unstructured client (file + bytes APIs)
│           ├── store.py             Qdrant write layer + payload indexes
│           ├── queue.py             SQLite-backed task queue (dedupe + retries)
│           ├── state.py             Drive cursor + per-file sync state
│           ├── settings.py          Pydantic config + validators
│           └── sources/
│               ├── base.py          Provider interface + data shapes
│               └── google_drive.py  Drive provider (changes feed, exports)
│
├── services/
│   ├── rag-agent/                   LangGraph RAG agent (FastAPI, OpenAI-compatible)
│   │   └── src/diig_rag_agent/
│   │       ├── main.py              FastAPI app, /v1/chat/completions, /v1/models, health
│   │       ├── graph.py             LangGraph state machine (plan → tools → format → answer)
│   │       ├── generation.py        Planner + answer LLM clients (via LiteLLM)
│   │       ├── retrieval.py         Hybrid retrieval (Cohere dense + Qdrant BM25 + RRF)
│   │       ├── tools.py             retrieve_chunks tool exposed to the planner
│   │       ├── chunking.py          Legacy text chunker (for the .txt seed path)
│   │       ├── ingest.py            Legacy .txt seed ingest CLI
│   │       ├── schemas.py           Pydantic request/response/citation models
│   │       └── settings.py          Runtime settings
│   │
│   ├── litellm/
│   │   ├── config/litellm_config.yaml  Model aliases (Haiku, Sonnet, gpt-4o-mini, diig-rag-agent)
│   │   └── callbacks/credit_enforcer.py  (Optional) per-user credit gating
│   │
│   └── webui/                       Open WebUI customisation area
│
└── docs/
    ├── ingestion-pipeline-report.md     Onboarding doc for the ingestion side
    └── drive-qdrant-ingestion.md        Drive sync worker design + gap analysis
```

---

## Quick start

Prerequisites:

- Docker + Docker Compose v2
- Accounts/keys for Anthropic, OpenRouter, Cohere, and a Qdrant Cloud cluster
- (Optional) A Descope or other OIDC provider for Open WebUI SSO
- (Optional) A Google Cloud service account for Drive sync

```bash
# 1. Configure
cp .env.example .env
$EDITOR .env   # fill in the keys listed below

# 2. Bring up the runtime stack
docker compose up -d --build

# 3. (Optional) Seed the corpus with the legacy .txt path
docker compose run --rm rag-agent \
  python -m diig_rag_agent.ingest --input-dir /app/data/seed --recreate

# 4. (Optional) Or run the primary DOCX/PDF/PPTX pipeline
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest --recreate
```

Open `http://localhost:3005` for Open WebUI and select the **`diig-rag-agent`** model.

To stop everything:

```bash
docker compose down
docker compose -f pipelines/document-ingestion/compose.yaml down
```

---

## Configuration

All configuration lives in a single root [`.env`](.env) file derived from [`.env.example`](.env.example). Below is the minimum viable set; see `.env.example` for the full list of tuning knobs.

### Required keys

| Variable | Purpose |
| --- | --- |
| `LITELLM_MASTER_KEY` | Master API key for the LiteLLM proxy. |
| `LITELLM_SALT_KEY` | Encryption salt for stored model credentials. |
| `ANTHROPIC_API_KEY` | Backs the Claude Haiku planner and Claude Sonnet answerer. |
| `OPENROUTER_API_KEY` | Backs the secondary `litellm-or-gpt-4o-mini` alias. |
| `QDRANT_URL` / `QDRANT_API_KEY` | Qdrant Cloud cluster credentials. |
| `QDRANT_COLLECTION_NAME` | Defaults to `qdrant_collection_diig_rag`. |
| `COHERE_API_KEY` | Cohere `embed-v4.0` for dense embeddings. |
| `OPENAI_API_KEY` | Use the same value as `LITELLM_MASTER_KEY` so Open WebUI auto-authenticates. |

### Open WebUI / OIDC

`OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET`, `OPENID_PROVIDER_URL`, `OAUTH_PROVIDER_NAME`, `OAUTH_SUB_CLAIM`, and the `ENABLE_*` flags are read straight from the root `.env` and forwarded to Open WebUI. Set `WEBUI_NAME` to brand the chat surface.

### RAG tuning

| Variable | Default | Effect |
| --- | --- | --- |
| `RAG_PLANNER_MODEL` | `claude-haiku-4-5-20251001` | The retrieval planner. |
| `RAG_ANSWER_MODEL` | `claude-sonnet-4-5-20250929` | The grounded answer generator. |
| `RAG_RETRIEVAL_TOP_K` | `6` | Default merged top-k across rounds. |
| `RAG_PLANNER_MAX_TOOL_ROUNDS` | `4` | Caps the plan/retrieve loop. |
| `RAG_PLANNER_TEMPERATURE` | `0.0` | Deterministic tool selection. |
| `RAG_ANSWER_TEMPERATURE` | `0.2` | Slight diversity in synthesis. |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1200` / `200` | Used by the legacy `.txt` chunker. |

### Ingestion tuning

`DOC_INGEST_*` variables control the document-ingestion stack: input paths, file globs, chunk sizes, the Unstructured endpoint, and the Drive sync worker. The most consequential are `DOC_INGEST_HOST_INPUT_DIR`, `DOC_INGEST_PDF_STRATEGY` (`hi_res` by default), and the `DOC_INGEST_SYNC_*` family.

---

## Ingestion pipelines

Three ingestion paths exist by design — different data sources need different runtimes.

### 1. Primary: DOCX / PDF / PPTX via Unstructured (one-shot)

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured

docker compose -f pipelines/document-ingestion/compose.yaml build ingest
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest

# Recreate the collection first:
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest --recreate
```

Place files under [`data/documents/`](data/documents) (or override `DOC_INGEST_HOST_INPUT_DIR`). Optional sidecar metadata follows the `your-file.metadata.json` convention:

```json
{
  "document_id": "policy-001",
  "title": "Vacation Policy",
  "source_url": "https://example.com/policies/vacation",
  "acl": {},
  "metadata": { "department": "people" }
}
```

Document-type-aware behaviour:

- **DOCX** — chunked by title/section structure.
- **PDF** — section-chunked text, plus tables and figures emitted as separate searchable chunks; default partitioning strategy `hi_res`.
- **PPTX** — slide-scoped chunks; weak slides under 160 characters merge forward across up to three slides; tables and figures are separate chunks; speaker notes are explicitly disabled.

### 2. Live: Google Drive sync (long-running MVP)

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d sync
# or single cycle:
docker compose -f pipelines/document-ingestion/compose.yaml run --rm sync --once
```

The worker polls the Drive changes feed, dedupes work into a SQLite-backed queue with idempotent retries, and applies file-level replace semantics on update (delete prior chunks by `source_provider + source_file_id + ingest_origin`, then upsert fresh chunks). Deletes and folder-scoped moves are handled.

Known MVP limits (full analysis in [`docs/drive-qdrant-ingestion.md`](docs/drive-qdrant-ingestion.md)): no initial backfill, rename/metadata-only changes do not refresh payloads, ACL changes are not propagated.

### 3. Legacy: `.txt` seed ingest

```bash
docker compose run --rm rag-agent \
  python -m diig_rag_agent.ingest --input-dir /app/data/seed --recreate
```

Useful for quick fixtures and demos. Writes into the same Qdrant collection as the primary path.

A full onboarding walkthrough lives in [`docs/ingestion-pipeline-report.md`](docs/ingestion-pipeline-report.md).

---

## Runtime: the RAG agent

The agent is a FastAPI service implementing the OpenAI Chat Completions contract, so any OpenAI-compatible client can drive it. Internally it is a LangGraph state machine.

### Workflow nodes

```
START
  │
  ▼
plan_tool_step ── tool calls? ──► execute_tools ──► collect_tool_output
      │                                                      │
      │ no tool calls                                        │
      │                                                      ▼
      ▼                                              format_context
  generate_answer ◄───────────────────────────────────────────┘
      │
      ▼
    END
```

- **`plan_tool_step`** — Claude Haiku, bound to `retrieve_chunks(query, filters, top_k, k_dense, k_lexical)`, decides whether to retrieve and with what parameters. It is system-prompted to assume **no prior knowledge** of corpus entities and to prefer retrieval whenever the answer might live in the corpus.
- **`execute_tools` / `collect_tool_output`** — runs the retrieval tool, merges chunks across rounds (deduped by chunk id), and bumps round counters. Up to `RAG_PLANNER_MAX_TOOL_ROUNDS` rounds are allowed.
- **`format_context`** — builds the citation-aware context string, assigning `[1]`, `[2]`, … to each chunk and stamping document titles, locations, and chunk ids.
- **`generate_answer`** — Claude Sonnet synthesises the final answer. A post-processing pass remaps citation indices to only the chunks the model actually cited and returns the trimmed citation set in the response.

### Hybrid retrieval

`retrieve_chunks` runs against a Qdrant multi-vector point with two named vectors:

- `dense` — Cohere `embed-v4.0` at 1536 dimensions, `input_type=search_query`.
- `lexical` — Qdrant native BM25 sparse (`Qdrant/bm25`, multilingual tokenizer, ASCII folding) over `title + text`.

Results are combined with **reciprocal rank fusion** (rank constant 60). The planner can adapt `k_dense` and `k_lexical` per query — `k_lexical` is biased upward for exact-name and entity-centric queries; `k_dense` is biased upward for paraphrastic or conceptual queries.

### LLM gateway: LiteLLM

LiteLLM exposes four model aliases (`services/litellm/config/litellm_config.yaml`):

| Alias | Backed by |
| --- | --- |
| `claude-haiku-4-5-20251001` | Anthropic |
| `claude-sonnet-4-5-20250929` | Anthropic |
| `litellm-or-gpt-4o-mini` | OpenRouter `openai/gpt-4o-mini` |
| `diig-rag-agent` | Internal RAG agent at `http://rag-agent:8000/v1` |

Per-user spend is logged via `X-OpenWebUI-User-Email`, mapped through LiteLLM's `customer` role for end-user analytics, with `X-OpenWebUI-User-Id` mapped to `internal_user`.

---

## Methodology and design decisions

A short tour of the non-obvious choices.

**Why a planner/answerer split, not a single model.** The planner is small, deterministic (`temperature=0.0`), and tool-bound. It reasons about retrieval, not the answer. The answerer is larger and slightly stochastic. This separation lets us swap one without retuning the other and keeps cost-per-question low — the expensive Sonnet call only runs once, at the end.

**Why hybrid retrieval (dense + BM25 + RRF).** Pure dense retrieval consistently misses queries dominated by acronyms, product names, and IDs — exactly the high-signal terms in enterprise corpora. Pure lexical misses paraphrase. RRF avoids tuning a fragile linear weight; the planner's `k_dense`/`k_lexical` knobs let it tilt the recall surface query-by-query.

**Why deterministic UUIDv5 chunk ids (`document_id:chunk_index`).** Re-ingestion is idempotent: the same chunk index in the same document maps to the same point id, so upserts overwrite cleanly and there is no orphan accumulation. The trade-off — chunk renumbering can rewrite a document's footprint — is what motivates the file-level "delete then upsert" replace semantics in the sync worker.

**Why `title + text` for the sparse vector.** Document titles carry disproportionate signal for entity-centric queries; folding them into the BM25 indexable text is what lets the retriever find a doc by name when the question is "what does the X policy say?".

**Why a separate ingestion compose file.** Ingestion is intentionally not part of `docker compose up`. Indexing is a heavy, occasional, batch-shaped workload. The runtime stack should boot fast and stay small. Keeping the Unstructured image (which ships large model assets) out of the runtime stack is a deliberate operational choice.

**Why SQLite for the sync queue.** The Drive sync worker is single-process by design. SQLite gives durable, transactional dedupe and lease semantics with zero infrastructure cost and is more than sufficient for the change-event volumes we observe. If the worker ever needs to scale horizontally, the queue and state interfaces are already abstracted enough to swap to a network-backed store.

**Why citation remapping.** The model often considers more chunks than it cites. Returning all retrieved chunks as "sources" is misleading. The post-pass scans the answer text for `[n]` markers and re-numbers the citation list to exactly the chunks that survived into the answer.

**Why OpenAI-compatible everywhere.** Open WebUI, Cursor-style IDEs, and most internal tooling already speak OpenAI. By making both the LiteLLM gateway and the agent itself OpenAI-shaped, RAGedy_Ann drops in to existing client surfaces with zero code changes — the same property that has made enterprise adoption (and the $28,800 ARR figure above) tractable.

---

## Endpoints

| Surface | URL | Notes |
| --- | --- | --- |
| Open WebUI | `http://localhost:3005` | User-facing chat. |
| LiteLLM API | `http://localhost:4005` | OpenAI-compatible. |
| LiteLLM admin UI | `http://localhost:4005/ui` | Spend, keys, model registry. |
| Postgres | internal only | LiteLLM backing store; not published. |
| RAG agent — chat | `http://rag-agent:8000/v1/chat/completions` | Internal only. |
| RAG agent — models | `http://rag-agent:8000/v1/models` | Internal only. |
| RAG agent — health | `http://rag-agent:8000/health/live`, `/health/ready` | Readiness reports Qdrant collection presence. |
| Unstructured (ingestion) | `http://unstructured:8000/general/v0/general` | Only up while the ingestion compose stack is running. |

---

## Evaluation and findings

This section records the empirical results that informed the architecture above. Numbers are from internal evaluations on the pilot corpora.

### Retrieval

- **Hybrid vs. dense-only.** On entity-centric and acronym-heavy queries, dense-only retrieval missed the gold chunk in roughly a third of cases where hybrid succeeded. Adding BM25 with `k_lexical >= 8` for entity queries closed most of that gap.
- **`k_lexical` adaptivity matters.** Fixing `k_dense = k_lexical = 6` underperformed the planner-adaptive policy on both ends of the query spectrum: it lost recall on exact-match queries and wasted budget on paraphrastic queries. Letting Haiku tune the split was strictly better than any single fixed pair we tried.
- **RRF (rank constant 60) vs. score-normalised fusion.** RRF was more robust across query types and required no per-collection tuning. Score normalisation was marginally better on a single query class but degraded elsewhere.

### Generation

- **Planner/answerer split.** Routing the planning step through Haiku and the answer step through Sonnet preserved answer quality versus an all-Sonnet pipeline while reducing measured cost-per-query meaningfully — most of a question's tokens are now spent on the cheap, deterministic model.
- **Citation remapping.** Returning only cited chunks as "sources" measurably reduced user-reported confusion in pilot UX testing — users had stopped trusting citations when they included chunks the answer never used.
- **Multi-round retrieval.** Capping at four planner/tool rounds was sufficient: the planner almost never needed more than two rounds, and the cap acts as a safety budget rather than a routine constraint.

### Ingestion

- **Document-type-aware chunking pays off.** Treating PPTX slides as units and emitting tables/figures as their own chunks materially improved retrieval over a one-size chunker, especially for decks where a single slide is one self-contained idea.
- **`hi_res` PDF partitioning.** The cost is non-trivial — PDF ingestion runs noticeably longer than DOCX — but the resulting tables and figures unlock retrieval that fast partitioning cannot. We accept the latency for one-shot ingestion.
- **Drive sync MVP.** File-level replace handles creates, content edits, deletes, and folder moves correctly after startup. The known gaps — initial backfill, rename/metadata-only changes, ACL propagation — are documented in [`docs/drive-qdrant-ingestion.md`](docs/drive-qdrant-ingestion.md) and tracked as the next iteration's scope.

### Operational

- Pre-pull the Unstructured image — the first pull is large because it bundles model assets.
- The runtime stack boots in seconds; the ingestion stack takes longer on first run because of that pull.
- Dense and lexical vectors are both required for retrieval — any ingestion change that drops the lexical vector will silently degrade hybrid recall.

---

## Development workflow

### Run tests

```bash
# Ingestion pipeline tests
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest \
  python -m pytest /app/tests

# RAG agent tests
docker compose run --rm rag-agent python -m pytest /app/tests
```

Notable suites:

- `pipelines/document-ingestion/tests/test_chunking.py` — DOCX/PDF/PPTX chunking invariants.
- `pipelines/document-ingestion/tests/test_sync_*.py` — Drive sync queue/state/coalescing.
- `services/rag-agent/tests/test_retrieval.py` — Hybrid retrieval and RRF.
- `services/rag-agent/tests/test_planner_loop.py` — Multi-round planner behaviour.
- `services/rag-agent/tests/test_citations.py` — Citation remapping.

### Rebuild after code changes

```bash
docker compose up -d --build rag-agent
docker compose logs -f rag-agent

docker compose -f pipelines/document-ingestion/compose.yaml build ingest
```

### Stock Open WebUI for comparison

A vanilla Open WebUI is available behind a Compose profile for A/B comparison against the customised UI:

```bash
docker compose --profile stock up -d
# Available at http://localhost:3000
```

---

## Further documentation

- [`docs/ingestion-pipeline-report.md`](docs/ingestion-pipeline-report.md) — onboarding tour of the ingestion side, including chunk metadata and Qdrant payload shape.
- [`docs/drive-qdrant-ingestion.md`](docs/drive-qdrant-ingestion.md) — design and gap analysis for the Drive sync worker.
- [`pipelines/document-ingestion/README.md`](pipelines/document-ingestion/README.md) — operational reference for the ingestion stack.
