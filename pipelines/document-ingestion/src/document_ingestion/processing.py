from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from qdrant_client import models

from .chunking import ChunkBuildResult, build_document_chunks
from .settings import Settings
from .store import CohereEmbedder, make_point
from .unstructured_api import DOCX_MIME_TYPE, PDF_MIME_TYPE, PPTX_MIME_TYPE

SUPPORTED_DOCUMENT_TYPES: dict[str, dict[str, Any]] = {
    ".docx": {
        "doc_type": "docx",
        "mime_type": DOCX_MIME_TYPE,
        "extract_image_block_types": (),
        "extra_fields": (),
    },
    ".pdf": {
        "doc_type": "pdf",
        "mime_type": PDF_MIME_TYPE,
        "extract_image_block_types": ("Image", "Table"),
        "extra_fields": (),
    },
    ".pptx": {
        "doc_type": "pptx",
        "mime_type": PPTX_MIME_TYPE,
        "extract_image_block_types": (),
        "extra_fields": (("include_slide_notes", "false"),),
    },
}

MIME_TYPE_TO_EXTENSION: dict[str, str] = {
    DOCX_MIME_TYPE: ".docx",
    PDF_MIME_TYPE: ".pdf",
    PPTX_MIME_TYPE: ".pptx",
}


@dataclass(frozen=True)
class DocumentConfig:
    doc_type: str
    mime_type: str
    strategy: str | None
    extract_image_block_types: tuple[str, ...]
    extra_fields: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PointBuildInput:
    document_id: str
    title: str
    source_url: str | None
    acl: dict[str, Any]
    extra_metadata: dict[str, Any]
    doc_type: str
    mime_type: str
    source_file_sha256: str | None
    source_modified_at: str | None
    file_name: str
    file_path: str
    ingest_origin: str | None = None
    source_provider: str | None = None
    source_file_id: str | None = None
    source_revision_fingerprint: str | None = None
    source_content_hash: str | None = None


def now_utc_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


# Hash in-memory file bytes so sync can track content changes without temp files.
def sha256_bytes(content: bytes) -> str:
    hasher = hashlib.sha256()
    hasher.update(content)
    return hasher.hexdigest()


def sha256_file(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_modified_at(file_path: Path) -> str:
    timestamp = file_path.stat().st_mtime
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


# Resolve the ingest settings for a file from its extension or MIME type.
def infer_document_config(
    *,
    file_name: str,
    mime_type: str | None,
    settings: Settings,
) -> DocumentConfig:
    suffix = Path(file_name).suffix.lower().strip()
    base_config: dict[str, Any] | None = None

    if suffix in SUPPORTED_DOCUMENT_TYPES:
        base_config = dict(SUPPORTED_DOCUMENT_TYPES[suffix])
    elif mime_type and mime_type in MIME_TYPE_TO_EXTENSION:
        extension = MIME_TYPE_TO_EXTENSION[mime_type]
        base_config = dict(SUPPORTED_DOCUMENT_TYPES[extension])

    if base_config is None:
        raise ValueError(f"Unsupported document type for file={file_name}, mime_type={mime_type}")

    doc_type = str(base_config["doc_type"])
    strategy: str | None
    if doc_type == "pdf":
        strategy = settings.pdf_strategy
    elif doc_type == "pptx":
        strategy = settings.pptx_strategy
    else:
        strategy = None

    resolved_mime_type = str(mime_type or base_config["mime_type"])

    return DocumentConfig(
        doc_type=doc_type,
        mime_type=resolved_mime_type,
        strategy=strategy,
        extract_image_block_types=tuple(base_config.get("extract_image_block_types") or ()),
        extra_fields=tuple(base_config.get("extra_fields") or ()),
    )


# Turn Unstructured elements into chunked, embedded Qdrant points with shared payload fields.
def build_points_from_unstructured(
    *,
    settings: Settings,
    embedder: CohereEmbedder,
    element_dicts: list[dict[str, Any]],
    point_input: PointBuildInput,
) -> tuple[list[models.PointStruct], ChunkBuildResult]:
    chunk_build = build_document_chunks(
        element_dicts,
        doc_type=point_input.doc_type,
        max_characters=settings.chunk_max_characters,
        new_after_n_chars=settings.chunk_soft_max_characters,
        overlap=settings.chunk_overlap,
        overlap_all=settings.chunk_overlap_all,
        multipage_sections=settings.chunk_multipage_sections,
        combine_text_under_n_chars=settings.chunk_combine_text_under_n_chars,
    )
    chunks = chunk_build.chunks
    if not chunks:
        raise RuntimeError("document produced no chunks")

    embeddings = embedder.embed_texts(
        [chunk.text for chunk in chunks],
        input_type="search_document",
    )

    ingested_at = now_utc_iso()
    points: list[models.PointStruct] = []

    for chunk_index, (chunk, vector) in enumerate(zip(chunks, embeddings, strict=True), start=1):
        metadata: dict[str, Any] = {
            **point_input.extra_metadata,
            **chunk.metadata,
            "chunk_index": chunk_index,
            "file_name": point_input.file_name,
            "file_path": point_input.file_path,
            "source_format": point_input.doc_type,
            "file_mime_type": point_input.mime_type,
            "source_file_sha256": point_input.source_file_sha256,
            "source_modified_at": point_input.source_modified_at,
            "ingested_at": ingested_at,
        }
        if point_input.source_content_hash:
            metadata["source_content_hash"] = point_input.source_content_hash

        payload: dict[str, Any] = {
            "document_id": point_input.document_id,
            "title": point_input.title,
            "source_url": point_input.source_url,
            "chunk_location": chunk.location,
            "chunk_type": chunk.chunk_type,
            "acl": point_input.acl,
            "text": chunk.text,
            "doc_type": point_input.doc_type,
            "metadata": metadata,
        }
        if point_input.ingest_origin:
            payload["ingest_origin"] = point_input.ingest_origin
        if point_input.source_provider:
            payload["source_provider"] = point_input.source_provider
        if point_input.source_file_id:
            payload["source_file_id"] = point_input.source_file_id
        if point_input.source_revision_fingerprint:
            payload["source_revision_fingerprint"] = point_input.source_revision_fingerprint

        points.append(
            make_point(
                document_id=point_input.document_id,
                chunk_index=chunk_index,
                vector=vector,
                payload=payload,
            )
        )

    return points, chunk_build


# Yield supported local files in a stable order so one-off ingest and sync follow the same rules.
def iter_supported_documents(root: Path, pattern: str) -> Iterable[Path]:
    import fnmatch

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_DOCUMENT_TYPES:
            continue
        if not fnmatch.fnmatch(path.name, pattern):
            continue
        yield path
