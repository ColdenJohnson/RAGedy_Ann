from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, Sequence


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _iso_now() -> str:
    return _utc_now().isoformat()


@dataclass(frozen=True)
class QueueTaskPayload:
    source_path: str | None = None
    content_hash: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class NewQueueTask:
    op_key: str
    provider: str
    source_file_id: str
    operation: str
    revision_fingerprint: str
    payload: QueueTaskPayload
    not_before: str | None = None


@dataclass(frozen=True)
class QueueTask:
    id: int
    op_key: str
    provider: str
    source_file_id: str
    operation: str
    revision_fingerprint: str
    attempts: int
    payload: QueueTaskPayload


class TaskQueue(Protocol):
    def enqueue_many(self, tasks: Sequence[NewQueueTask]) -> int:
        ...

    def claim_ready(self, *, limit: int, lease_seconds: int) -> list[QueueTask]:
        ...

    def mark_succeeded(self, task_id: int) -> None:
        ...

    def mark_failed(
        self,
        *,
        task_id: int,
        error: str,
        max_retries: int,
        retry_base_seconds: int,
    ) -> None:
        ...


class SqliteTaskQueue(TaskQueue):
    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # Add new tasks only if we have not already seen the same operation key.
    def enqueue_many(self, tasks: Sequence[NewQueueTask]) -> int:
        if not tasks:
            return 0
        created = 0
        with self._connect() as connection:
            for task in tasks:
                now = _iso_now()
                payload_json = json.dumps(
                    {
                        "source_path": task.payload.source_path,
                        "content_hash": task.payload.content_hash,
                        "metadata": task.payload.metadata or {},
                    },
                    ensure_ascii=False,
                )
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO sync_tasks (
                        op_key,
                        provider,
                        source_file_id,
                        operation,
                        revision_fingerprint,
                        payload_json,
                        status,
                        attempts,
                        next_run_at,
                        lease_until,
                        last_error,
                        created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'queued', 0, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        task.op_key,
                        task.provider,
                        task.source_file_id,
                        task.operation,
                        task.revision_fingerprint,
                        payload_json,
                        task.not_before or now,
                        now,
                        now,
                    ),
                )
                if cursor.rowcount > 0:
                    created += 1
        return created

    # Lease ready tasks to this worker and return them in oldest-first order.
    def claim_ready(self, *, limit: int, lease_seconds: int) -> list[QueueTask]:
        if limit <= 0:
            return []

        lease_until = (_utc_now().timestamp() + lease_seconds)
        lease_until_iso = datetime.fromtimestamp(lease_until, tz=UTC).isoformat()
        now = _iso_now()

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sync_tasks
                SET status='queued', lease_until=NULL, updated_at=?
                WHERE status='running' AND lease_until IS NOT NULL AND lease_until <= ?
                """,
                (now, now),
            )

            rows = connection.execute(
                """
                SELECT id
                FROM sync_tasks
                WHERE status='queued' AND next_run_at <= ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, limit),
            ).fetchall()

            task_ids = [int(row["id"]) for row in rows]
            if not task_ids:
                return []

            claimed_ids: list[int] = []
            for task_id in task_ids:
                cursor = connection.execute(
                    """
                    UPDATE sync_tasks
                    SET status='running', lease_until=?, updated_at=?
                    WHERE id=? AND status='queued'
                    """,
                    (lease_until_iso, now, task_id),
                )
                if cursor.rowcount > 0:
                    claimed_ids.append(task_id)

            if not claimed_ids:
                return []

            placeholders = ",".join("?" for _ in claimed_ids)
            task_rows = connection.execute(
                f"""
                SELECT id, op_key, provider, source_file_id, operation, revision_fingerprint, attempts, payload_json
                FROM sync_tasks
                WHERE id IN ({placeholders}) AND status='running'
                ORDER BY created_at ASC
                """,
                tuple(claimed_ids),
            ).fetchall()

        return [self._row_to_task(row) for row in task_rows]

    # Mark a task complete so it will not be retried.
    def mark_succeeded(self, task_id: int) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sync_tasks
                SET status='succeeded', lease_until=NULL, last_error=NULL, updated_at=?
                WHERE id=?
                """,
                (_iso_now(), task_id),
            )

    # Requeue a failed task with backoff, or end it when retries are exhausted.
    def mark_failed(
        self,
        *,
        task_id: int,
        error: str,
        max_retries: int,
        retry_base_seconds: int,
    ) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT attempts FROM sync_tasks WHERE id=?",
                (task_id,),
            ).fetchone()
            if row is None:
                return
            attempts = int(row["attempts"]) + 1
            now = _utc_now()

            if attempts > max_retries:
                connection.execute(
                    """
                    UPDATE sync_tasks
                    SET status='failed', attempts=?, lease_until=NULL, last_error=?, updated_at=?
                    WHERE id=?
                    """,
                    (attempts, error[:2000], now.isoformat(), task_id),
                )
                return

            delay_seconds = max(1, retry_base_seconds) * (2 ** max(attempts - 1, 0))
            jitter_seconds = attempts % 3
            next_run_at = now.timestamp() + delay_seconds + jitter_seconds
            next_run_at_iso = datetime.fromtimestamp(next_run_at, tz=UTC).isoformat()
            connection.execute(
                """
                UPDATE sync_tasks
                SET status='queued', attempts=?, lease_until=NULL, next_run_at=?, last_error=?, updated_at=?
                WHERE id=?
                """,
                (
                    attempts,
                    next_run_at_iso,
                    error[:2000],
                    now.isoformat(),
                    task_id,
                ),
            )

    def _row_to_task(self, row: sqlite3.Row) -> QueueTask:
        payload_raw = row["payload_json"]
        payload = json.loads(payload_raw) if isinstance(payload_raw, str) and payload_raw.strip() else {}
        return QueueTask(
            id=int(row["id"]),
            op_key=str(row["op_key"]),
            provider=str(row["provider"]),
            source_file_id=str(row["source_file_id"]),
            operation=str(row["operation"]),
            revision_fingerprint=str(row["revision_fingerprint"]),
            attempts=int(row["attempts"]),
            payload=QueueTaskPayload(
                source_path=payload.get("source_path"),
                content_hash=payload.get("content_hash"),
                metadata=payload.get("metadata"),
                ),
            )

    # Create the queue table the first time the sync worker starts.
    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    op_key TEXT NOT NULL UNIQUE,
                    provider TEXT NOT NULL,
                    source_file_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    revision_fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    next_run_at TEXT NOT NULL,
                    lease_until TEXT NULL,
                    last_error TEXT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sync_tasks_ready
                ON sync_tasks (status, next_run_at, created_at)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection
