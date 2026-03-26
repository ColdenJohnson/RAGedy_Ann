from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .chunking import build_document_chunks
from .settings import get_settings
from .store import CohereEmbedder, QdrantChunkStore, make_point
from .unstructured_api import (
    DOCX_MIME_TYPE,
    PDF_MIME_TYPE,
    PPTX_MIME_TYPE,
    UnstructuredClient,
)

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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Partition DOCX, PDF, and PPTX files with Unstructured and index them into Qdrant.",
    )
    parser.add_argument(
        "--input-dir",
        help="Directory to scan recursively for DOCX, PDF, and PPTX files.",
    )
    parser.add_argument(
        "--pattern",
        help="Glob pattern used to select documents inside the input directory.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the target Qdrant collection before ingesting.",
    )
    return parser.parse_args()


def _load_sidecar_metadata(file_path: Path) -> dict[str, Any]:
    metadata_path = file_path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _title_from_filename(file_path: Path) -> str:
    normalized = re.sub(r"[_-]+", " ", file_path.stem).strip()
    return normalized or file_path.stem


def _slugify(value: str) -> str:
    normalized = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")
    return slug or "document"


def _source_modified_at(file_path: Path) -> str:
    timestamp = file_path.stat().st_mtime
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def _file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _collect_documents(input_dir: Path, pattern: str) -> list[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_DOCUMENT_TYPES
        and fnmatch.fnmatch(path.name, pattern)
    )


def _document_config(file_path: Path, settings) -> dict[str, Any]:
    config = dict(SUPPORTED_DOCUMENT_TYPES[file_path.suffix.lower()])
    if config["doc_type"] == "pdf":
        config["strategy"] = settings.pdf_strategy
    elif config["doc_type"] == "pptx":
        config["strategy"] = settings.pptx_strategy
    else:
        config["strategy"] = None
    return config


def main() -> int:
    args = _parse_args()
    settings = get_settings()

    input_dir = Path(args.input_dir or settings.input_dir).resolve()
    pattern = args.pattern or settings.file_glob

    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    store = QdrantChunkStore(settings)
    store.ensure_collection(recreate=args.recreate)

    unstructured = UnstructuredClient(settings)
    unstructured.wait_until_ready()

    documents = _collect_documents(input_dir, pattern)
    if not documents:
        print(f"No supported documents found under {input_dir} matching {pattern}")
        return 0

    embedder = CohereEmbedder(settings)

    total_documents = 0
    total_chunks = 0
    failures: list[str] = []

    for file_path in documents:
        try:
            document_config = _document_config(file_path, settings)
            doc_type = str(document_config["doc_type"])
            mime_type = str(document_config["mime_type"])
            sidecar = _load_sidecar_metadata(file_path)
            document_id = str(sidecar.get("document_id") or _slugify(file_path.stem))
            title = str(sidecar.get("title") or _title_from_filename(file_path))
            source_url = sidecar.get("source_url")
            acl = sidecar.get("acl") if isinstance(sidecar.get("acl"), dict) else {}
            extra_metadata = sidecar.get("metadata") if isinstance(sidecar.get("metadata"), dict) else {}

            element_dicts = unstructured.partition_file(
                file_path,
                mime_type=mime_type,
                strategy=document_config.get("strategy"),
                extract_image_block_types=document_config.get("extract_image_block_types"),
                extra_fields=document_config.get("extra_fields"),
            )
            chunk_build = build_document_chunks(
                element_dicts,
                doc_type=doc_type,
                max_characters=settings.chunk_max_characters,
                new_after_n_chars=settings.chunk_soft_max_characters,
                overlap=settings.chunk_overlap,
                overlap_all=settings.chunk_overlap_all,
                multipage_sections=settings.chunk_multipage_sections,
                combine_text_under_n_chars=settings.chunk_combine_text_under_n_chars,
            )
            chunks = chunk_build.chunks
            for skipped_message in chunk_build.skipped_messages:
                print(f"{file_path.name}: {skipped_message}")
            if not chunks:
                raise RuntimeError("document produced no chunks")

            if settings.replace_existing_documents:
                store.delete_document(document_id)

            # TODO: Should this embedding maybe be done based on a summary sentence?
            embeddings = embedder.embed_texts(
                [chunk.text for chunk in chunks],
                input_type="search_document",
            )

            relative_path = str(file_path.relative_to(input_dir))
            document_sha256 = _file_sha256(file_path)
            source_modified_at = _source_modified_at(file_path)
            ingested_at = datetime.now(tz=UTC).isoformat()

            points = []
            for chunk_index, (chunk, vector) in enumerate(
                zip(chunks, embeddings, strict=True),
                start=1,
            ):
                payload = {
                    "document_id": document_id,
                    "title": title,
                    "source_url": source_url,
                    "chunk_location": chunk.location,
                    "chunk_type": chunk.chunk_type,
                    "acl": acl,
                    "text": chunk.text,
                    "doc_type": doc_type,
                    "metadata": {
                        **extra_metadata,
                        **chunk.metadata,
                        "chunk_index": chunk_index,
                        "file_name": file_path.name,
                        "file_path": relative_path,
                        "source_format": doc_type,
                        "file_mime_type": mime_type,
                        "source_file_sha256": document_sha256,
                        "source_modified_at": source_modified_at,
                        "ingested_at": ingested_at,
                    },
                }
                points.append(
                    make_point(
                        document_id=document_id,
                        chunk_index=chunk_index,
                        vector=vector,
                        payload=payload,
                    )
                )

            store.upsert_chunks(points)
            total_documents += 1
            total_chunks += len(points)
            print(
                f"Ingested {len(points)} chunks from {file_path.name} "
                f"(document_id={document_id})"
            )
        except Exception as exc:
            message = f"{file_path.name}: {exc}"
            failures.append(message)
            print(f"Failed to ingest {message}")

    print(
        f"Finished ingest: documents={total_documents}, chunks={total_chunks}, "
        f"collection={settings.qdrant_collection_name}"
    )

    if failures:
        print("Failures:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
