from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .processing import (
    PointBuildInput,
    build_points_from_unstructured,
    infer_document_config,
    sha256_bytes,
)
from .queue import NewQueueTask, QueueTaskPayload, SqliteTaskQueue
from .settings import get_settings
from .sources.base import SourceChange, SourceProvider
from .state import FileSyncState, SyncStateStore
from .store import CohereEmbedder, QdrantChunkStore
from .unstructured_api import UnstructuredClient


@dataclass(frozen=True)
class SyncRuntime:
    store: QdrantChunkStore
    embedder: CohereEmbedder
    unstructured: UnstructuredClient
    queue: SqliteTaskQueue
    state: SyncStateStore
    provider: SourceProvider
    ingest_origin: str
    max_retries: int
    retry_base_seconds: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Google Drive -> Qdrant incremental sync worker.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one poll/process cycle and exit.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the target Qdrant collection before syncing.",
    )
    return parser.parse_args()


# Start the sync worker, build its dependencies, and loop over poll/process cycles.
def main() -> int:
    args = _parse_args()
    settings = get_settings()
    provider = _build_provider(settings.sync_provider)

    runtime = SyncRuntime(
        store=QdrantChunkStore(settings),
        embedder=CohereEmbedder(settings),
        unstructured=UnstructuredClient(settings),
        queue=SqliteTaskQueue(settings.sync_state_db_path),
        state=SyncStateStore(settings.sync_state_db_path),
        provider=provider(settings),
        ingest_origin=settings.sync_ingest_origin,
        max_retries=settings.sync_max_retries,
        retry_base_seconds=settings.sync_retry_base_seconds,
    )

    runtime.store.ensure_collection(recreate=args.recreate)
    runtime.unstructured.wait_until_ready()

    cursor = runtime.state.get_cursor(runtime.provider.name)
    cursor = runtime.provider.ensure_cursor(cursor)
    runtime.state.set_cursor(runtime.provider.name, cursor)

    while True:
        cursor = _sync_cycle(runtime=runtime, cursor=cursor, settings=settings)
        if args.once:
            return 0
        time.sleep(settings.sync_poll_seconds)


# Poll one page of source changes, queue them, then work through ready tasks.
def _sync_cycle(*, runtime: SyncRuntime, cursor: str, settings) -> str:
    batch = runtime.provider.list_changes(
        cursor=cursor,
        batch_size=settings.sync_batch_size,
    )
    coalesced_changes = coalesce_changes(batch.changes)
    enqueued = _enqueue_changes(runtime, coalesced_changes, debounce_seconds=settings.sync_debounce_seconds)
    if enqueued > 0:
        print(
            f"Queued {enqueued} sync task(s) from {len(batch.changes)} change(s) "
            f"for provider={runtime.provider.name}"
        )

    runtime.state.set_cursor(runtime.provider.name, batch.cursor)
    _drain_queue(runtime=runtime, settings=settings)
    return batch.cursor


# Keep only the latest change per file within a single poll batch.
def coalesce_changes(changes: list[SourceChange]) -> list[SourceChange]:
    deduped: dict[tuple[str, str], SourceChange] = {}
    for change in changes:
        key = (change.provider, change.source_file_id)
        deduped[key] = change
    return list(deduped.values())


# Convert source changes into queued tasks with a small debounce window.
def _enqueue_changes(runtime: SyncRuntime, changes: list[SourceChange], *, debounce_seconds: int) -> int:
    tasks: list[NewQueueTask] = []
    not_before = (
        datetime.now(tz=UTC) + timedelta(seconds=max(0, int(debounce_seconds)))
    ).isoformat()
    for change in changes:
        op_key = _op_key(change)
        tasks.append(
            NewQueueTask(
                op_key=op_key,
                provider=change.provider,
                source_file_id=change.source_file_id,
                operation=change.operation,
                revision_fingerprint=change.revision_fingerprint,
                payload=QueueTaskPayload(
                    source_path=change.source_path,
                    content_hash=change.content_hash,
                    metadata=change.metadata or {},
                ),
                not_before=not_before,
            )
        )
    return runtime.queue.enqueue_many(tasks)


# Keep claiming ready tasks until the queue is empty for this cycle.
def _drain_queue(*, runtime: SyncRuntime, settings) -> None:
    while True:
        claimed = runtime.queue.claim_ready(
            limit=settings.sync_queue_claim_limit,
            lease_seconds=settings.sync_task_lease_seconds,
        )
        if not claimed:
            return

        for task in claimed:
            try:
                _process_task(runtime=runtime, task=task, settings=settings)
                runtime.queue.mark_succeeded(task.id)
            except Exception as exc:
                runtime.queue.mark_failed(
                    task_id=task.id,
                    error=str(exc),
                    max_retries=runtime.max_retries,
                    retry_base_seconds=runtime.retry_base_seconds,
                )
                _record_task_error_state(runtime=runtime, task=task, error=str(exc))
                print(
                    f"Task failed for provider={task.provider}, file_id={task.source_file_id}: {exc}"
                )


# Apply one delete or upsert task from source state through to Qdrant.
def _process_task(*, runtime: SyncRuntime, task, settings) -> None:
    existing_state = runtime.state.get_file_state(
        provider=task.provider,
        source_file_id=task.source_file_id,
    )

    if _is_noop_by_state(existing_state=existing_state, task=task):
        runtime.state.upsert_file_state(
            provider=task.provider,
            source_file_id=task.source_file_id,
            revision_fingerprint=task.revision_fingerprint,
            content_hash=task.payload.content_hash,
            source_path=task.payload.source_path,
            tombstoned=(task.operation == "delete"),
            error=None,
        )
        return

    if task.operation == "delete":
        runtime.store.delete_source_file_chunks(
            source_provider=task.provider,
            source_file_id=task.source_file_id,
            ingest_origin=runtime.ingest_origin,
        )
        runtime.state.upsert_file_state(
            provider=task.provider,
            source_file_id=task.source_file_id,
            revision_fingerprint=task.revision_fingerprint,
            content_hash=task.payload.content_hash,
            source_path=task.payload.source_path,
            tombstoned=True,
            error=None,
        )
        print(f"Deleted chunks for provider={task.provider}, file_id={task.source_file_id}")
        return

    source_change = SourceChange(
        provider=task.provider,
        source_file_id=task.source_file_id,
        operation=task.operation,
        revision_fingerprint=task.revision_fingerprint,
        content_hash=task.payload.content_hash,
        source_path=task.payload.source_path,
        metadata=task.payload.metadata or {},
    )
    source_document = runtime.provider.fetch_document(source_change)

    if (
        existing_state is not None
        and existing_state.last_content_hash
        and source_document.content_hash
        and existing_state.last_content_hash == source_document.content_hash
    ):
        runtime.state.upsert_file_state(
            provider=task.provider,
            source_file_id=task.source_file_id,
            revision_fingerprint=source_document.revision_fingerprint,
            content_hash=source_document.content_hash,
            source_path=source_document.source_path,
            tombstoned=False,
            error=None,
        )
        return

    config = infer_document_config(
        file_name=source_document.file_name,
        mime_type=source_document.mime_type,
        settings=settings,
    )
    element_dicts = runtime.unstructured.partition_bytes(
        file_bytes=source_document.content_bytes,
        file_name=source_document.file_name,
        mime_type=config.mime_type,
        strategy=config.strategy,
        extract_image_block_types=config.extract_image_block_types,
        extra_fields=config.extra_fields,
    )

    points, chunk_build = build_points_from_unstructured(
        settings=settings,
        embedder=runtime.embedder,
        element_dicts=element_dicts,
        point_input=PointBuildInput(
            document_id=f"gdrive:{source_document.source_file_id}",
            title=source_document.title,
            source_url=source_document.source_url,
            acl=source_document.acl or {},
            extra_metadata=source_document.metadata or {},
            doc_type=config.doc_type,
            mime_type=config.mime_type,
            source_file_sha256=sha256_bytes(source_document.content_bytes),
            source_modified_at=source_document.source_modified_at,
            file_name=source_document.file_name,
            file_path=source_document.source_path or source_document.file_name,
            ingest_origin=runtime.ingest_origin,
            source_provider=source_document.provider,
            source_file_id=source_document.source_file_id,
            source_revision_fingerprint=source_document.revision_fingerprint,
            source_content_hash=source_document.content_hash,
        ),
    )

    runtime.store.delete_source_file_chunks(
        source_provider=task.provider,
        source_file_id=task.source_file_id,
        ingest_origin=runtime.ingest_origin,
    )
    runtime.store.upsert_chunks(points)
    for skipped_message in chunk_build.skipped_messages:
        print(f"{source_document.file_name}: {skipped_message}")

    runtime.state.upsert_file_state(
        provider=task.provider,
        source_file_id=task.source_file_id,
        revision_fingerprint=source_document.revision_fingerprint,
        content_hash=source_document.content_hash,
        source_path=source_document.source_path,
        tombstoned=False,
        error=None,
    )
    print(
        f"Upserted {len(points)} chunk(s) for provider={task.provider}, file_id={task.source_file_id}"
    )


# Skip work when the queued task already matches the file state we have stored.
def _is_noop_by_state(*, existing_state: FileSyncState | None, task) -> bool:
    if existing_state is None:
        return False
    if existing_state.last_revision_fingerprint != task.revision_fingerprint:
        return False
    if task.payload.content_hash and existing_state.last_content_hash != task.payload.content_hash:
        return False
    if task.operation == "delete":
        return existing_state.tombstoned
    return not existing_state.tombstoned


# Save the latest error without losing the last known good file state.
def _record_task_error_state(*, runtime: SyncRuntime, task, error: str) -> None:
    existing_state = runtime.state.get_file_state(
        provider=task.provider,
        source_file_id=task.source_file_id,
    )
    runtime.state.upsert_file_state(
        provider=task.provider,
        source_file_id=task.source_file_id,
        revision_fingerprint=task.revision_fingerprint
        or (existing_state.last_revision_fingerprint if existing_state else None),
        content_hash=task.payload.content_hash
        or (existing_state.last_content_hash if existing_state else None),
        source_path=task.payload.source_path
        or (existing_state.last_source_path if existing_state else None),
        tombstoned=existing_state.tombstoned if existing_state else False,
        error=error,
    )


# Resolve the configured source provider implementation.
def _build_provider(provider_name: str):
    normalized = provider_name.strip().lower()
    if normalized == "google_drive":
        from .sources.google_drive import GoogleDriveProvider

        return GoogleDriveProvider
    raise ValueError(f"Unsupported sync provider: {provider_name}")


# Build a stable task key so repeated change events collapse into one queued operation.
def _op_key(change: SourceChange) -> str:
    raw = (
        f"{change.provider}|{change.source_file_id}|{change.operation}|"
        f"{change.revision_fingerprint}|{change.content_hash or ''}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
