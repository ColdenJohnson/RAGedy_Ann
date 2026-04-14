from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


def _iso_now() -> str:
    return datetime.now(tz=UTC).isoformat()


@dataclass(frozen=True)
class FileSyncState:
    provider: str
    source_file_id: str
    last_revision_fingerprint: str | None
    last_content_hash: str | None
    last_source_path: str | None
    last_synced_at: str | None
    last_success_at: str | None
    last_error_at: str | None
    last_error: str | None
    tombstoned: bool


class SyncStateStore:
    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # Read the last Drive cursor so the worker can continue from the previous poll position.
    def get_cursor(self, provider: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT cursor_token FROM sync_cursors WHERE provider=?",
                (provider,),
            ).fetchone()
        if row is None:
            return None
        value = row["cursor_token"]
        return str(value) if value is not None and str(value).strip() else None

    # Save the newest Drive cursor after a poll cycle finishes.
    def set_cursor(self, provider: str, cursor_token: str) -> None:
        now = _iso_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sync_cursors (provider, cursor_token, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(provider) DO UPDATE
                SET cursor_token=excluded.cursor_token, updated_at=excluded.updated_at
                """,
                (provider, cursor_token, now),
            )

    # Load the last known sync result for one source file.
    def get_file_state(self, provider: str, source_file_id: str) -> FileSyncState | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT provider, source_file_id, last_revision_fingerprint, last_content_hash, last_source_path,
                       last_synced_at, last_success_at, last_error_at, last_error, tombstoned
                FROM file_sync_state
                WHERE provider=? AND source_file_id=?
                """,
                (provider, source_file_id),
            ).fetchone()
        if row is None:
            return None
        return FileSyncState(
            provider=str(row["provider"]),
            source_file_id=str(row["source_file_id"]),
            last_revision_fingerprint=_to_nullable_str(row["last_revision_fingerprint"]),
            last_content_hash=_to_nullable_str(row["last_content_hash"]),
            last_source_path=_to_nullable_str(row["last_source_path"]),
            last_synced_at=_to_nullable_str(row["last_synced_at"]),
            last_success_at=_to_nullable_str(row["last_success_at"]),
            last_error_at=_to_nullable_str(row["last_error_at"]),
            last_error=_to_nullable_str(row["last_error"]),
            tombstoned=bool(int(row["tombstoned"])),
        )

    # Record the newest known state for a file, including success/error timestamps and tombstones.
    def upsert_file_state(
        self,
        *,
        provider: str,
        source_file_id: str,
        revision_fingerprint: str | None,
        content_hash: str | None,
        source_path: str | None,
        tombstoned: bool,
        error: str | None = None,
    ) -> None:
        now = _iso_now()
        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT last_success_at, last_error_at
                FROM file_sync_state
                WHERE provider=? AND source_file_id=?
                """,
                (provider, source_file_id),
            ).fetchone()
            existing_last_success_at = (
                _to_nullable_str(existing["last_success_at"]) if existing is not None else None
            )
            existing_last_error_at = (
                _to_nullable_str(existing["last_error_at"]) if existing is not None else None
            )
            if error:
                next_last_success_at = existing_last_success_at
                next_last_error_at = now
            else:
                next_last_success_at = now
                next_last_error_at = existing_last_error_at

            connection.execute(
                """
                INSERT INTO file_sync_state (
                    provider,
                    source_file_id,
                    last_revision_fingerprint,
                    last_content_hash,
                    last_source_path,
                    last_synced_at,
                    last_success_at,
                    last_error_at,
                    last_error,
                    tombstoned,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, source_file_id) DO UPDATE
                SET
                    last_revision_fingerprint=excluded.last_revision_fingerprint,
                    last_content_hash=excluded.last_content_hash,
                    last_source_path=excluded.last_source_path,
                    last_synced_at=excluded.last_synced_at,
                    last_success_at=excluded.last_success_at,
                    last_error_at=excluded.last_error_at,
                    last_error=excluded.last_error,
                    tombstoned=excluded.tombstoned,
                    updated_at=excluded.updated_at
                """,
                (
                    provider,
                    source_file_id,
                    revision_fingerprint,
                    content_hash,
                    source_path,
                    now,
                    next_last_success_at,
                    next_last_error_at,
                    error[:2000] if error else None,
                    int(tombstoned),
                    now,
                ),
            )

    # Create the state tables and backfill newer columns for older SQLite files.
    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_cursors (
                    provider TEXT PRIMARY KEY,
                    cursor_token TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS file_sync_state (
                    provider TEXT NOT NULL,
                    source_file_id TEXT NOT NULL,
                    last_revision_fingerprint TEXT NULL,
                    last_content_hash TEXT NULL,
                    last_source_path TEXT NULL,
                    last_synced_at TEXT NULL,
                    last_success_at TEXT NULL,
                    last_error_at TEXT NULL,
                    last_error TEXT NULL,
                    tombstoned INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (provider, source_file_id)
                )
                """
            )
            _ensure_column(
                connection=connection,
                table_name="file_sync_state",
                column_name="last_success_at",
                column_ddl="TEXT NULL",
            )
            _ensure_column(
                connection=connection,
                table_name="file_sync_state",
                column_name="last_error_at",
                column_ddl="TEXT NULL",
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection


def _to_nullable_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _ensure_column(
    *,
    connection: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_ddl: str,
) -> None:
    rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    existing_columns = {str(row["name"]) for row in rows}
    if column_name in existing_columns:
        return
    connection.execute(
        f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_ddl}"
    )
