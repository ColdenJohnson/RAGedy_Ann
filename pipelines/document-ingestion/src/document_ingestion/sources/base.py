from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class SourceChange:
    provider: str
    source_file_id: str
    operation: str
    revision_fingerprint: str
    content_hash: str | None = None
    source_path: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SourceChangeBatch:
    cursor: str
    changes: list[SourceChange]


@dataclass(frozen=True)
class SourceDocument:
    provider: str
    source_file_id: str
    file_name: str
    mime_type: str
    content_bytes: bytes
    revision_fingerprint: str
    content_hash: str | None
    title: str
    source_path: str | None = None
    source_url: str | None = None
    source_modified_at: str | None = None
    acl: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class SourceProvider(Protocol):
    name: str

    def ensure_cursor(self, cursor: str | None) -> str:
        ...

    def list_changes(self, *, cursor: str, batch_size: int) -> SourceChangeBatch:
        ...

    def fetch_document(self, change: SourceChange) -> SourceDocument:
        ...
