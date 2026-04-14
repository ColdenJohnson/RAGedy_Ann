from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from .processing import (
    DocumentConfig,
    PointBuildInput,
    build_points_from_unstructured,
    infer_document_config,
    iter_supported_documents,
    sha256_file,
    source_modified_at,
)
from .settings import get_settings
from .store import CohereEmbedder, QdrantChunkStore
from .unstructured_api import UnstructuredClient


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


# Reuse the shared file-discovery rules so one-off ingest matches sync support rules.
def _collect_documents(input_dir: Path, pattern: str) -> list[Path]:
    return list(iter_supported_documents(input_dir, pattern))


# Adapt the shared document config into the older dict shape used by this CLI.
def _document_config(file_path: Path, settings) -> dict[str, Any]:
    config = infer_document_config(
        file_name=file_path.name,
        mime_type=None,
        settings=settings,
    )
    return _config_dict(config)


def _config_dict(config: DocumentConfig) -> dict[str, Any]:
    return {
        "doc_type": config.doc_type,
        "mime_type": config.mime_type,
        "strategy": config.strategy,
        "extract_image_block_types": config.extract_image_block_types,
        "extra_fields": config.extra_fields,
    }


# Run the one-off local ingest flow using the shared processing helpers.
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
            document_config = infer_document_config(
                file_name=file_path.name,
                mime_type=None,
                settings=settings,
            )
            doc_type = document_config.doc_type
            mime_type = document_config.mime_type
            sidecar = _load_sidecar_metadata(file_path)
            document_id = str(sidecar.get("document_id") or _slugify(file_path.stem))
            title = str(sidecar.get("title") or _title_from_filename(file_path))
            source_url = sidecar.get("source_url")
            acl = sidecar.get("acl") if isinstance(sidecar.get("acl"), dict) else {}
            extra_metadata = sidecar.get("metadata") if isinstance(sidecar.get("metadata"), dict) else {}

            element_dicts = unstructured.partition_file(
                file_path,
                mime_type=mime_type,
                strategy=document_config.strategy,
                extract_image_block_types=document_config.extract_image_block_types,
                extra_fields=document_config.extra_fields,
            )
            points, chunk_build = build_points_from_unstructured(
                settings=settings,
                embedder=embedder,
                element_dicts=element_dicts,
                point_input=PointBuildInput(
                    document_id=document_id,
                    title=title,
                    source_url=source_url,
                    acl=acl,
                    extra_metadata=extra_metadata,
                    doc_type=doc_type,
                    mime_type=mime_type,
                    source_file_sha256=sha256_file(file_path),
                    source_modified_at=source_modified_at(file_path),
                    file_name=file_path.name,
                    file_path=str(file_path.relative_to(input_dir)),
                ),
            )
            for skipped_message in chunk_build.skipped_messages:
                print(f"{file_path.name}: {skipped_message}")

            if settings.replace_existing_documents:
                store.delete_document(document_id)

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
