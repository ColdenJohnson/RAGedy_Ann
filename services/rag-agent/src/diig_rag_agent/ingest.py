from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .chunking import split_text
from .retrieval import Retriever
from .settings import get_settings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest .txt files into Qdrant for the DIIG RAG agent.")
    parser.add_argument(
        "--input-dir",
        default="/app/data/seed",
        help="Directory to scan recursively for .txt files.",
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
    return file_path.stem.replace("_", " ").replace("-", " ").strip().title() or file_path.stem


def main() -> int:
    args = _parse_args()
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    settings = get_settings()
    retriever = Retriever(settings)
    retriever.store.ensure_collection(recreate=args.recreate)

    txt_files = sorted(path for path in input_dir.rglob("*.txt") if path.is_file())
    if not txt_files:
        print(f"No .txt files found under {input_dir}")
        return 0

    total_documents = 0
    total_chunks = 0

    for file_path in txt_files:
        raw_text = file_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            print(f"Skipping empty file: {file_path}")
            continue

        metadata = _load_sidecar_metadata(file_path)
        document_id = str(metadata.get("document_id") or file_path.stem)
        title = str(metadata.get("title") or _title_from_filename(file_path))
        source_url = metadata.get("source_url")
        acl = metadata.get("acl") if isinstance(metadata.get("acl"), dict) else {}
        extra_metadata = metadata.get("metadata") if isinstance(metadata.get("metadata"), dict) else {}

        chunks = split_text(
            raw_text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            print(f"Skipping file with no chunks: {file_path}")
            continue

        embeddings = retriever.embed_documents([chunk.text for chunk in chunks])
        points = []
        relative_path = str(file_path.relative_to(input_dir.parent))
        for chunk, vector in zip(chunks, embeddings, strict=True):
            payload = {
                "document_id": document_id,
                "source_url": source_url,
                "title": title,
                "chunk_location": chunk.location,
                "acl": acl,
                "text": chunk.text,
                "metadata": {
                    **extra_metadata,
                    "file_path": relative_path,
                    "chunk_index": chunk.index,
                },
            }
            points.append(
                retriever.make_point(
                    document_id=document_id,
                    chunk_index=chunk.index,
                    vector=vector,
                    payload=payload,
                )
            )

        retriever.store.upsert_chunks(points)
        total_documents += 1
        total_chunks += len(points)
        print(f"Ingested {len(points)} chunks from {file_path.name}")

    print(
        f"Finished ingest: documents={total_documents}, chunks={total_chunks}, "
        f"collection={settings.qdrant_collection_name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
