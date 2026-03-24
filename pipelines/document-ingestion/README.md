# Document Ingestion Pipeline

This pipeline is intentionally separate from the root `compose.yaml`.

It runs two containers from its own Compose stack:

- `unstructured`: local Unstructured API used to partition documents
- `ingest`: one-off DOCX chunking and indexing runner

## Default input

The runner reads DOCX files from `data/documents` by default through the mounted host path configured in `.env` or the compose default.

If you set `DOC_INGEST_HOST_INPUT_DIR` in the root `.env`, use a path that is either absolute or relative to `pipelines/document-ingestion/compose.yaml`.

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
