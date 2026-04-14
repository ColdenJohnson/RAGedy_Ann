# Ingestion Pipeline Report

This report is for a new developer getting oriented to the ingestion side of `RAGedy_Ann`.

## Executive Summary

There are currently two ingestion paths in the repo:

1. The current primary pipeline is the standalone document-ingestion stack in `pipelines/document-ingestion/`.
   It ingests `.docx`, `.pdf`, and `.pptx` files by calling a local Unstructured API, chunking the returned elements, embedding the chunks with Cohere, and upserting them into Qdrant.
2. A legacy ingestion path still exists in `services/rag-agent/src/diig_rag_agent/ingest.py`.
   It ingests `.txt` files from `data/seed/`, chunks them locally, embeds them with Cohere, and writes them into the same Qdrant collection.

There is also now an MVP sync worker in `pipelines/document-ingestion/src/document_ingestion/sync.py` that mirrors Google Drive changes into Qdrant using queue/state abstractions with idempotent retries. For update events, the MVP uses file-level replace semantics (delete existing vectors by provider/file/origin payload filter, then ingest fresh chunks).

The main application stack in the root `compose.yaml` does not run the primary document-ingestion flow by default. The ingestion flow is intentionally separate and is launched from `pipelines/document-ingestion/compose.yaml`.

The main destination for ingested knowledge is Qdrant. Postgres and Open WebUI storage exist in the broader stack, but they are not part of the custom ingestion pipeline described here.

## Current Architecture

### Primary document-ingestion path

The primary path lives under `pipelines/document-ingestion/` and has two containers:

- `unstructured`
  Runs the Unstructured API locally.
- `ingest`
  A one-off runner container that scans the input directory, calls Unstructured, builds chunks, embeds them, and writes them to Qdrant.

High-level flow:

1. The `ingest` runner scans the configured input directory recursively for supported files.
2. For each file, it optionally reads a sidecar metadata file named `your-file.metadata.json`.
3. It posts the file to the Unstructured API endpoint.
4. It converts the returned elements into searchable chunks with repo-specific chunking rules.
5. It embeds chunk text with Cohere.
6. It creates Qdrant points that contain a dense vector, a sparse lexical vector, and a payload with document, chunk, and file metadata.
7. It upserts those points into the configured Qdrant collection.

### Legacy seed path

The legacy path lives in `services/rag-agent/src/diig_rag_agent/ingest.py`.

It:

- scans `data/seed/` for `.txt` files
- optionally reads `*.metadata.json` sidecars
- chunks text locally with a simpler splitter
- embeds with Cohere
- upserts into the same Qdrant collection

This is still useful for quick seed data or very simple text ingestion, but it is no longer the primary path for richer documents.

## Current Commands

All commands below are current as documented in the repo and supported by the code.

### Primary document-ingestion stack

Start the Unstructured API:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured
```

Run ingestion with defaults:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Rebuild the ingestion runner after code changes:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml build ingest
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Recreate the Qdrant collection before ingesting:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest --recreate
```

Override the host input directory for a run:

```bash
DOC_INGEST_HOST_INPUT_DIR=/absolute/path/to/documents \
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Stop the standalone ingestion stack:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml down
```

### Legacy `.txt` seed ingest

Run legacy seed ingestion:

```bash
docker compose run --rm rag-agent python -m diig_rag_agent.ingest --input-dir /app/data/seed
```

Recreate the collection first:

```bash
docker compose run --rm rag-agent python -m diig_rag_agent.ingest --input-dir /app/data/seed --recreate
```

### Google Drive sync worker (MVP)

Run a single sync cycle:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm sync --once
```

Run continuously:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d sync
```

MVP sync semantics:

- `upsert` event: fetch file from Drive, parse via Unstructured API, delete prior vectors filtered by `source_provider + source_file_id + ingest_origin`, then upsert fresh chunks.
- `delete` event: delete vectors by the same payload filter and mark file tombstoned in sync state.
- Queue dedupes by operation key (`provider:file_id:operation:revision/content`) and retries safely.

## Current Endpoints

### Ingestion-related endpoints

- `http://unstructured:8000/general/v0/general`
  The internal Unstructured partition endpoint used by the primary ingestion runner.
- `http://unstructured:8000/`
  Used by the runner as a health/readiness probe base URL.

### Runtime endpoints that consume ingested data

- `http://rag-agent:8000/health/live`
  Liveness check for the RAG agent.
- `http://rag-agent:8000/health/ready`
  Readiness check; also reports whether the configured Qdrant collection exists.
- `http://rag-agent:8000/v1/models`
  OpenAI-compatible model listing for LiteLLM/Open WebUI integration.
- `http://rag-agent:8000/v1/chat/completions`
  OpenAI-compatible chat endpoint backed by retrieval and answer generation.

### User-facing / stack endpoints

- `http://localhost:3005`
  Open WebUI.
- `http://localhost:4005`
  LiteLLM API.
- `http://localhost:4005/ui`
  LiteLLM admin UI.

Important note: there is currently no custom HTTP endpoint in this repo that triggers the document-ingestion runner directly. Ingestion is run as a CLI/container job, not as a long-lived API service.

## Data Sources, Storage, and Data Flow

### Inputs

Primary path expected inputs:

- default host input directory: `data/documents/`
- supported extensions: `.docx`, `.pdf`, `.pptx`
- optional per-file sidecar metadata: `same-name.metadata.json`

Legacy path expected inputs:

- `data/seed/`
- supported extension: `.txt`
- optional per-file sidecar metadata: `same-name.metadata.json`

### What is currently in the repo

In this checkout, `data/seed/` exists and contains example seed data:

- `example-policy.txt`
- `example-policy.metadata.json`

At the time of writing, `data/documents/` does not exist in the workspace even though it is the documented default for the primary pipeline. A developer therefore needs to create it or override `DOC_INGEST_HOST_INPUT_DIR`.

### Sidecar metadata shape

Both ingestion paths support sidecar metadata similar to:

```json
{
  "document_id": "vacation-policy",
  "title": "DIIG Vacation Policy",
  "source_url": "https://example.local/hr/vacation-policy",
  "acl": {},
  "metadata": {
    "department": "hr"
  }
}
```

Fields currently used by ingestion:

- `document_id`
- `title`
- `source_url`
- `acl`
- `metadata`

If no sidecar exists:

- the primary pipeline derives `document_id` by slugifying the filename
- the legacy path uses the filename stem directly
- both derive a human-readable title from the filename

### Processing steps in the primary pipeline

1. File discovery
   The runner recursively scans the input directory and filters to supported extensions.
2. Document partitioning
   Each file is posted to Unstructured.
3. Chunk construction
   The repo builds its own searchable chunks from Unstructured elements.
4. Embedding
   Chunk text is embedded with Cohere using `input_type="search_document"`.
5. Storage
   Chunks are written to Qdrant as multi-vector points.

### Chunking behavior

Primary pipeline chunking is document-type-aware:

- DOCX
  Text is chunked by title/section structure.
- PDF
  Text is chunked similarly to DOCX, but tables and figures are also emitted as separate searchable chunks.
- PPTX
  Text is slide-scoped by default.
  Weak slides under 160 characters can merge forward across up to 3 slides.
  Tables and figures are also emitted as separate searchable chunks.
  Speaker notes are explicitly disabled.

Chunk metadata can include values such as:

- `page_numbers`
- `section_titles`
- `element_types`
- `languages`
- `slide_number`
- `slide_title`
- `page_number`
- `table_html`
- `parent_context`
- `chunk_index`
- `file_name`
- `file_path`
- `source_format`
- `file_mime_type`
- `source_file_sha256`
- `source_modified_at`
- `ingested_at`

### Qdrant destination

Both ingestion paths write into the Qdrant collection named by `QDRANT_COLLECTION_NAME`, defaulting to:

```text
qdrant_collection_diig_rag
```

The collection schema currently includes:

- dense vector named `dense`
- sparse vector named `lexical`

Payload indexes are created on:

- `document_id`
- `doc_type`
- `chunk_type`
- `source_provider`
- `source_file_id`
- `ingest_origin`

Point IDs are deterministic UUIDv5 values derived from:

```text
document_id:chunk_index
```

That makes re-ingestion stable as long as `document_id` and chunk numbering stay stable.

### Qdrant payload shape

Primary pipeline payloads typically contain:

- `document_id`
- `title`
- `source_url`
- `chunk_location`
- `chunk_type`
- `acl`
- `text`
- `doc_type`
- `metadata`

Legacy seed payloads are slightly leaner and typically contain:

- `document_id`
- `title`
- `source_url`
- `chunk_location`
- `acl`
- `text`
- `metadata`

The lexical sparse vector is built from `title + text`, not just chunk text.

## Databases and Files Involved

### Directly involved in ingestion

- Qdrant
  The actual knowledge store for ingested chunks.
- Host filesystem
  Source documents are read from mounted directories like `data/documents/` or `data/seed/`.
- Sidecar JSON files
  Optional metadata enrichment per document.

### Present in the stack but not part of custom ingestion

- Postgres
  Backing store for LiteLLM, not the destination for ingested document chunks.
- Open WebUI data volume
  Used by Open WebUI, but not by the custom `pipelines/document-ingestion` runner.

## APIs and External Services Being Used

### Unstructured API

Used by the primary pipeline to partition documents into elements.

Current behavior from code/config:

- endpoint defaults to `http://unstructured:8000/general/v0/general`
- supports an optional `unstructured-api-key` header
- PDF and PPTX default to `hi_res` strategy
- PDFs request extraction of `Image` and `Table` blocks
- PPTX sends `include_slide_notes=false`

### Cohere Embeddings API

Used by both ingestion paths for dense embeddings.

Current defaults:

- model: `embed-v4.0`
- vector size: `1536`

Input types used:

- `search_document` during ingestion
- `search_query` during retrieval

### Qdrant API

Used by both ingestion and retrieval.

Current usage includes:

- collection existence checks
- collection creation and deletion
- payload index creation
- upsert of multi-vector points
- dense vector search
- lexical sparse search

### LiteLLM

Not used by the ingestion job itself, but used by the runtime RAG service after data is ingested.

The `rag-agent` calls LiteLLM internally at:

- `http://litellm:4000/v1`

LiteLLM is configured to:

- proxy `litellm-or-gpt-4o-mini` to OpenRouter `openai/gpt-4o-mini`
- expose `diig-rag-agent` as an OpenAI-style model alias that forwards to the internal `rag-agent`

### OpenRouter

Used indirectly through LiteLLM for answer generation in the runtime path, not for ingestion.

## Retrieval Relationship to Ingestion

A new developer should know that ingestion is tightly coupled to the runtime retrieval shape.

The runtime retriever expects Qdrant points with:

- a dense vector named `dense`
- a sparse vector named `lexical`
- payload fields like `document_id`, `title`, `source_url`, `chunk_location`, `text`, `acl`, and `metadata`

Retrieval currently uses hybrid search:

- dense semantic retrieval in Qdrant
- lexical retrieval using Qdrant BM25 sparse vectors
- reciprocal rank fusion to combine the result sets

That means any ingestion change that alters payload names, vector names, or chunk ID stability can break retrieval behavior.

## Key Configuration

Core shared settings:

- `QDRANT_URL`
- `QDRANT_API_KEY`
- `QDRANT_COLLECTION_NAME`
- `QDRANT_VECTOR_SIZE`
- `COHERE_API_KEY`
- `COHERE_EMBED_MODEL`

Primary ingestion-specific settings:

- `DOC_INGEST_HOST_INPUT_DIR`
- `DOC_INGEST_INPUT_DIR`
- `DOC_INGEST_FILE_GLOB`
- `DOC_INGEST_UNSTRUCTURED_URL`
- `DOC_INGEST_UNSTRUCTURED_API_KEY`
- `DOC_INGEST_PDF_STRATEGY`
- `DOC_INGEST_PPTX_STRATEGY`
- `DOC_INGEST_EMBED_BATCH_SIZE`
- `DOC_INGEST_CHUNK_MAX_CHARACTERS`
- `DOC_INGEST_CHUNK_SOFT_MAX_CHARACTERS`
- `DOC_INGEST_CHUNK_OVERLAP`
- `DOC_INGEST_CHUNK_OVERLAP_ALL`
- `DOC_INGEST_CHUNK_MULTIPAGE_SECTIONS`
- `DOC_INGEST_CHUNK_COMBINE_UNDER_N_CHARS`
- `DOC_INGEST_REPLACE_EXISTING_DOCUMENTS`

Legacy ingest settings inherited from `rag-agent`:

- `RAG_CHUNK_SIZE`
- `RAG_CHUNK_OVERLAP`

## Practical Notes and Gotchas

- The primary ingestion flow is not part of the root `docker compose up -d --build`.
  You have to run the separate compose file under `pipelines/document-ingestion/`.
- The documented default input directory for the primary path is `data/documents/`, but that directory is not currently checked into this workspace.
- The primary pipeline deletes an existing document before re-upserting when `DOC_INGEST_REPLACE_EXISTING_DOCUMENTS=True`.
  Deletion is by `document_id`, so sidecar `document_id` stability matters.
- The Qdrant collection is shared by both the primary and legacy ingestion flows.
  Mixed content is possible.
- Legacy `.txt` points do not currently include `doc_type` or `chunk_type`.
  If you add retrieval filters on those fields, legacy seed documents will not match unless they are re-ingested with those fields.
- Retrieval depends on both dense and lexical vectors being present.
  If ingestion is changed to only write dense vectors, hybrid retrieval will degrade or break.
- The `rag-agent` service ensures the collection exists at startup, but it does not run the primary document-ingestion job.
- Point IDs are deterministic, which is helpful for idempotent re-ingestion but also means chunk numbering changes can effectively rewrite a document's footprint in Qdrant.

## Recommended Mental Model

Think of the current system as:

1. Ingestion jobs turn files into normalized chunk records in Qdrant.
2. The `rag-agent` retrieves those chunk records with hybrid search.
3. LiteLLM and Open WebUI sit in front of the `rag-agent` for user-facing chat.

If you are debugging ingestion, the most important checkpoints are:

1. Is the input directory mounted correctly?
2. Did Unstructured return sensible elements?
3. Did chunking produce the right chunk boundaries and metadata?
4. Did Cohere return embeddings of the expected size?
5. Did Qdrant receive both dense and lexical vectors with the expected payload fields?
