# Document Ingestion Pipeline

This pipeline is intentionally separate from the root `compose.yaml`.

It runs two containers from its own Compose stack:

- `unstructured`: local Unstructured API used to partition documents
- `ingest`: one-off DOCX/PDF/PPTX chunking and indexing runner
- `sync`: long-running Google Drive sync worker (MVP) that mirrors source files into Qdrant

## Default input

The runner reads DOCX, PDF, and PPTX files from `data/documents` by default through the mounted host path configured in `.env` or the compose default.

If you set `DOC_INGEST_HOST_INPUT_DIR` in the root `.env`, use a path that is either absolute or relative to `pipelines/document-ingestion/compose.yaml`.

The default `DOC_INGEST_FILE_GLOB` is `*`; the runner filters to supported document extensions internally.

## Commands

Start the local Unstructured API:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured
```

The first pull of the Unstructured image is large and can take a while because it includes model assets.

Run ingestion against the default input directory:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

If you changed the ingestion code, rebuild the runner image first:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml build ingest
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Recreate the Qdrant collection before indexing:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest --recreate
```

Use a different host directory for documents:

```bash
DOC_INGEST_HOST_INPUT_DIR=/absolute/path/to/documents \
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```

Stop the pipeline stack:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml down
```

Behavior notes:

- PDF text is chunked similarly to DOCX text.
- PPTX text remains slide-scoped by default, but weak slides with less than 160 characters merge forward across up to 3 slides.
- PDF/PPTX tables and figures are stored as separate searchable chunks.
- Speaker notes are ignored.

## Google Drive sync worker (MVP)

The sync worker supports:

- provider abstraction (`google_drive` in MVP)
- queue/task abstraction (SQLite-backed, in-process worker)
- event batching + idempotent retries
- source state tracking (cursor + revision/content fingerprints)
- file-level replace semantics for updates:
  - delete existing chunks by Qdrant payload filter (`source_provider`, `source_file_id`, `ingest_origin`)
  - ingest the full fresh chunk set
- when `DOC_INGEST_SYNC_GOOGLE_FOLDER_ID` is set, files moved out of that folder are treated as delete events

### Required configuration for sync

Keep existing ingestion settings (`QDRANT_*`, `COHERE_*`, `DOC_INGEST_UNSTRUCTURED_*`) and add:

- `DOC_INGEST_SYNC_PROVIDER=google_drive`
- `DOC_INGEST_SYNC_STATE_DB_PATH=/workspace/state/doc_ingest_sync.db`
- `DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_PATH` **or** `DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_JSON`
- if using credentials path in compose, mount the file under `/workspace/credentials` (default host mount: `DOC_INGEST_HOST_SYNC_CREDENTIALS_DIR`)

Optional but commonly used:

- `DOC_INGEST_SYNC_GOOGLE_IMPERSONATE_USER`
- `DOC_INGEST_SYNC_GOOGLE_FOLDER_ID`
- `DOC_INGEST_SYNC_GOOGLE_SHARED_DRIVE_ID`
- `DOC_INGEST_SYNC_GOOGLE_INCLUDE_SHARED_DRIVES`
- polling/retry tuning: `DOC_INGEST_SYNC_POLL_SECONDS`, `DOC_INGEST_SYNC_BATCH_SIZE`, `DOC_INGEST_SYNC_MAX_RETRIES`

### Where API keys go

- Qdrant: `QDRANT_URL`, `QDRANT_API_KEY`
- Cohere: `COHERE_API_KEY`
- Unstructured:
  - local container: `DOC_INGEST_UNSTRUCTURED_URL=http://unstructured:8000/general/v0/general`, key optional
  - hosted Unstructured API: set `DOC_INGEST_UNSTRUCTURED_URL` and `DOC_INGEST_UNSTRUCTURED_API_KEY`
- Google Drive:
  - service account credentials via `DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_PATH` (recommended)
  - or raw JSON in `DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_JSON`
  - for the default compose mount, place the JSON file at:
    - host: `${DOC_INGEST_HOST_SYNC_CREDENTIALS_DIR}/service-account.json`
    - container path: `/workspace/credentials/service-account.json`
    - then set `DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_PATH=/workspace/credentials/service-account.json`

### Run sync worker

Start Unstructured:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d unstructured
```

Run sync continuously:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml up -d sync
```

Run a single poll/process cycle:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm sync --once
```

Recreate collection before first sync:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm sync --recreate --once
```

### Backward compatibility

The original one-off `ingest` pipeline is still supported and unchanged. You can continue running:

```bash
docker compose -f pipelines/document-ingestion/compose.yaml run --rm ingest
```
