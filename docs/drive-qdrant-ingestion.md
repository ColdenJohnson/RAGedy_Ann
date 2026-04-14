# Drive -> Qdrant Ingestion Change Scan

Reviewed against the current working tree on 2026-04-14.

## Overall Take

This change adds an MVP sync worker that watches Google Drive changes, turns supported files into chunks, embeds them, and writes them to Qdrant.

The design is reasonable for an MVP and is strongest at handling supported file creates, content edits, and deletes that happen after the worker has already started. It is not yet a full mirror of every possible Drive change.

## New Scripts

| File | What it does | Why it matters |
| --- | --- | --- |
| `pipelines/document-ingestion/src/document_ingestion/processing.py` | Shared helper layer for document type detection, hashing, timestamps, file discovery, and building Qdrant points from Unstructured output. | This removes duplicated ingest logic and lets the one-off ingest path and the new sync path build chunks in the same way. |
| `pipelines/document-ingestion/src/document_ingestion/queue.py` | SQLite-backed task queue with dedupe, leasing, retry scheduling, and success/failure tracking. | This is the worker's "to-do list" so sync jobs can be retried safely instead of being lost on a temporary failure. |
| `pipelines/document-ingestion/src/document_ingestion/state.py` | Stores the Drive cursor and the last known sync state for each file. | This is the worker's memory. It lets the sync loop know what it has already processed. |
| `pipelines/document-ingestion/src/document_ingestion/sync.py` | Main long-running sync worker. Polls Drive changes, queues work, fetches files, partitions them, embeds them, deletes old chunks, and upserts new ones. | This is the new Drive -> Qdrant pipeline entrypoint. |
| `pipelines/document-ingestion/src/document_ingestion/sources/base.py` | Defines the common data shapes and provider interface used by the sync worker. | This makes the worker provider-based, even though only Google Drive is implemented right now. |
| `pipelines/document-ingestion/src/document_ingestion/sources/google_drive.py` | Google Drive provider. Reads change events, decides whether each event is an upsert or delete, downloads or exports file bytes, and returns normalized document data. | This is the Drive-specific adapter that makes the generic sync worker usable. |

## New Test Files

| File | What it checks |
| --- | --- |
| `pipelines/document-ingestion/tests/test_google_drive_provider.py` | Moving a file out of the watched folder becomes a delete event. |
| `pipelines/document-ingestion/tests/test_sync_coalesce.py` | When the same file changes multiple times in one batch, the latest event wins. |
| `pipelines/document-ingestion/tests/test_sync_queue.py` | Queue dedupes identical tasks and stops retrying when retries are exhausted. |
| `pipelines/document-ingestion/tests/test_sync_state.py` | Cursor storage, file-state storage, and error timestamp behavior. |

## Existing Files Changed

| File | What changed | Reason / effect |
| --- | --- | --- |
| `pipelines/document-ingestion/src/document_ingestion/ingest.py` | Old one-off ingest code now calls shared helpers from `processing.py` instead of keeping its own copy of document config, hashing, chunk building, and point building. | Keeps the one-off ingest path and sync path aligned so they produce the same kind of payloads and chunks. |
| `pipelines/document-ingestion/src/document_ingestion/settings.py` | Added sync settings for provider, polling, debounce, queue lease, retries, state DB path, ingest origin, queue claim size, and Google credentials/folder/shared-drive options. Added validators for these new values. | Makes the worker configurable and fails earlier on obviously bad config. |
| `pipelines/document-ingestion/src/document_ingestion/store.py` | Payload indexes are now created for `source_provider`, `source_file_id`, and `ingest_origin`. Added `delete_source_file_chunks(...)`. | This is what allows the sync worker to delete only the chunks that came from one Drive file. |
| `pipelines/document-ingestion/src/document_ingestion/unstructured_api.py` | Added `partition_bytes(...)`. `partition_file(...)` now reads bytes and forwards to the new method. | Sync downloads files into memory, so it needs a byte-based API instead of only a file-path API. |
| `pipelines/document-ingestion/compose.yaml` | Added a new `sync` service and mounted state + credentials folders. Removed the large inline env block from `ingest`. | Lets the repo run a long-lived sync worker and centralizes settings in `.env` plus Python defaults instead of duplicating them in Compose. |
| `pipelines/document-ingestion/requirements.txt` | Added `google-api-python-client` and `google-auth`. | Needed for Google Drive access. |
| `pipelines/document-ingestion/README.md` | Added sync worker documentation, config, commands, and behavior notes. | Documents how to run the new worker and what its MVP behavior is supposed to be. |

## What the Pipeline Handles Today

| Drive change | Status | Notes |
| --- | --- | --- |
| Create a supported file after the worker starts | Yes | If the file is supported and Drive emits a change event, it should be downloaded, parsed, embedded, and stored. |
| Edit the contents of a supported file | Yes | The worker rebuilds the full chunk set for that file and replaces the old chunks. |
| Delete or trash a file | Yes | The worker deletes Qdrant chunks that match that source file. |
| Move a file out of the watched folder | Yes, with limits | This works only when `DOC_INGEST_SYNC_GOOGLE_FOLDER_ID` is set. The provider turns "out of folder" changes into delete events. |
| Move a file into the watched folder | Usually | If Drive emits a change and the file is supported, it should be treated like an upsert. |
| Multiple quick edits to the same file | Mostly | The latest change in a single poll batch wins. Older queued tasks can still run later, but most become harmless no-ops after state checks. |

## Gaps, Risks, and MVP Inefficiencies

### Biggest functional gaps

- Initial backfill is missing. On a brand-new state DB, the worker asks Drive for the current start token and begins from "now". Existing files already sitting in Drive are not imported automatically.
- Rename-only and metadata-only changes are not handled correctly. If the file bytes stay the same, the worker skips re-upserting chunks, so titles, file names, file paths, and other payload metadata in Qdrant can stay stale.
- ACL and permission changes are not handled. The provider always returns `acl={}`, so access changes in Drive never reach Qdrant.
- Unsupported Drive items are not filtered early. Folders, shortcuts, unsupported Google Workspace types, and unsupported regular file types can be queued and then fail repeatedly.

### Places where the pipeline can break down

- The update flow is "delete old chunks, then upsert new chunks". If deletion succeeds and the later upsert fails, the document disappears from Qdrant until a retry succeeds.
- `--once` only handles one change page, not a full backlog. If there are more than `DOC_INGEST_SYNC_BATCH_SIZE` pending changes, one `--once` run will not fully catch up.
- The folder filter is applied after reading the Drive change feed, not before. On a large Drive, unrelated files outside the target folder can still generate delete tasks and state rows.
- The provider stores only the file name as `source_path`, not a real folder path. That means folder moves inside the watched scope are not represented accurately in payload metadata.

### Redundancies and not-so-efficient parts

- The same sync file bytes are hashed twice: once in the Google Drive provider and again when building Qdrant payload metadata.
- Files are fully loaded into memory. That now happens for both Drive sync and local `partition_file(...)`, so large files create avoidable memory pressure.
- The queue and state tables do not have any cleanup path, so the SQLite DB will grow over time.
- The folder-scoped sync still watches broader Drive changes and turns many out-of-scope events into delete no-ops. That is noisy and wasteful, even if it is acceptable for a first MVP.

## Bottom Line

This is a solid first pass for supported-file create, edit, and delete events after startup. The biggest missing pieces are initial backfill, correct handling of rename or metadata-only changes, and better filtering of unsupported or out-of-scope Drive items.

If the goal is "keep Qdrant roughly current for a watched set of Drive documents," this is close enough for MVP. If the goal is "faithfully mirror all Drive state changes," it is not there yet.

## Verification Note

I reviewed the code and the new tests, but I could not run the Python test files in this environment because the local Python launcher is inaccessible here.
