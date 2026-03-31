# ragedy_ann

This repo now runs as a clean, isolated Docker Compose stack from the repository root.

## Services

- `db`: Postgres backing store for LiteLLM
- `rag-agent`: LangGraph-based RAG agent exposed as an OpenAI-compatible model backend
- `litellm`: OpenAI-compatible proxy and spend tracking
- `open-webui`: user-facing chat and document UI

## Repo layout

- `compose.yaml`: canonical stack entrypoint
- `.env` / `.env.example`: single root-level runtime configuration
- `data/seed/`: `.txt` documents to ingest into Qdrant Cloud
- `data/documents/`: DOCX, PDF, and PPTX documents for the separate Unstructured ingestion pipeline
- `pipelines/document-ingestion/`: standalone document chunking and indexing stack
- `services/rag-agent/`: LangGraph RAG agent service, retrieval layer, and ingestion CLI
- `services/litellm/`: LiteLLM config
- `services/open-webui/`: Open WebUI customization area

## Start the stack

```bash
docker compose up -d --build
```

Use this from the repo root only.

## Required config

Runtime configuration now lives in the root [`.env`](/Users/colden/Documents/VSCode/RAGedy_Ann/.env) file. Start from [`.env.example`](/Users/colden/Documents/VSCode/RAGedy_Ann/.env.example).

Required LiteLLM values:

- `LITELLM_MASTER_KEY`
- `LITELLM_SALT_KEY`
- `ANTHROPIC_API_KEY`
- `OPENROUTER_API_KEY`

Required RAG values:

- `QDRANT_URL`
- `QDRANT_API_KEY`
- `QDRANT_COLLECTION_NAME`
- `COHERE_API_KEY`

Open WebUI and OIDC settings also live in the same root `.env`.

If you want Open WebUI to come up already authenticated against LiteLLM with no UI-side API setup, set this in the root `.env` to the same shared value as `LITELLM_MASTER_KEY`:

```bash
OPENAI_API_KEY=...
```

The base URL is already wired to the internal Compose network as `http://litellm:4000/v1`.

This stack uses a fresh Compose project name and fresh named volumes, so it does not reuse the older LiteLLM or Open WebUI data volumes.

## RAG model routing

LiteLLM now exposes a second model alias:

- `diig-rag-agent`

Open WebUI can call this model through LiteLLM with no frontend changes because LiteLLM routes it to the internal `rag-agent` service, which exposes `/v1/chat/completions` and `/v1/models`.

The `rag-agent` service is stateless and separated into:

- LangGraph workflow orchestration
- Qdrant retrieval
- Cohere embeddings
- internal retrieval planning via Claude Haiku through LiteLLM alias `claude-haiku-4-5-20251001`
- internal answer generation via Claude Sonnet through LiteLLM alias `claude-sonnet-4-5-20250929`

## Ingest DOCX, PDF, and PPTX documents with Unstructured

The primary document ingestion flow now lives outside the main runtime stack in [`pipelines/document-ingestion`](/Users/colden/Documents/VSCode/RAGedy_Ann/pipelines/document-ingestion).

It uses:

- a local Unstructured API container
- a separate one-off ingestion runner container
- the existing Cohere and Qdrant configuration from the root [`.env`](/Users/colden/Documents/VSCode/RAGedy_Ann/.env)

Default document location:

- [`data/documents`](/Users/colden/Documents/VSCode/RAGedy_Ann/data/documents)

Default supported file types:

- `.docx`
- `.pdf`
- `.pptx`

The default ingest glob is now `*`; the pipeline filters to those supported extensions internally.

Start the local Unstructured API:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured
```

Run document ingestion:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

If you changed the ingestion code, rebuild the runner image first:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml build ingest
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Recreate the Qdrant collection before ingestion:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest --recreate
```

To stop the pipeline stack:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml down
```

## Legacy `.txt` seed ingest

Put `.txt` files under [`data/seed`](/Users/colden/Documents/VSCode/RAGedy_Ann/data/seed).

Optional metadata sidecar:

- `your-file.txt`
- `your-file.metadata.json`

Example metadata file:

```json
{
  "document_id": "policy-001",
  "title": "Vacation Policy",
  "source_url": "https://example.com/policies/vacation",
  "acl": {},
  "metadata": {
    "department": "people"
  }
}
```

To ingest or re-ingest the seed directory:

```bash
docker compose run --rm rag-agent python -m diig_rag_agent.ingest --input-dir /app/data/seed
```

To recreate the collection before ingesting:

```bash
docker compose run --rm rag-agent python -m diig_rag_agent.ingest --input-dir /app/data/seed --recreate
```

## Endpoints

- Open WebUI: http://localhost:3005
- LiteLLM admin/UI: http://localhost:4005/ui
- LiteLLM API: http://localhost:4005
- RAG agent health: internal only at `http://rag-agent:8000/health/live`
- Postgres: internal only (not published to the host)



TO RUN INGESTION:

docker compose -f pipelines/document-ingestion/compose.yaml build ingest
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
Note: optional --recreate flag can be passed in

docker compose up -d --build rag-agent
Note: optional docker compose up -d --build --force-recreate rag-agent
docker compose logs -f rag-agent


docker compose --profile stock up -d
