#!/usr/bin/env python3
"""
ingest.py — CLI for adding documents to a Chroma Cloud collection.

Supported formats:
    .pdf              — pypdf page extraction
    .docx             — python-docx paragraph extraction
    .html / .htm      — BeautifulSoup tag stripping
    .txt .md .rst     — UTF-8 plain text
    .csv .json .yaml  — UTF-8 plain text
    .toml .log        — UTF-8 plain text
    stdin             — UTF-8 plain text

Usage:
    .venv/bin/python ingest.py --collection my-docs --file notes.md
    .venv/bin/python ingest.py --collection my-docs --file report.pdf
    echo "Some text." | .venv/bin/python ingest.py --collection my-docs

Connection is configured via .env in this directory:
    CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE
"""

import argparse
import hashlib
import os
import sys
from datetime import datetime, timezone

import chromadb
from dotenv import load_dotenv

load_dotenv()


# ── File readers ──────────────────────────────────────────────────────────────

def _read_docx(path: str) -> str:
    """Extract text from a Word document, joining paragraphs with double newlines."""
    import docx
    doc = docx.Document(path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_pdf(path: str) -> str:
    """Extract text from a PDF; each page becomes a separate block."""
    import pypdf
    reader = pypdf.PdfReader(path)
    return "\n\n".join(
        page.extract_text() for page in reader.pages if page.extract_text()
    )


def _read_html(path: str) -> str:
    """Strip HTML tags and return readable text."""
    from bs4 import BeautifulSoup
    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")
    return soup.get_text(separator="\n\n")


def _read_file(path: str) -> str:
    """Route to the appropriate reader based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return _read_docx(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in (".html", ".htm"):
        return _read_html(path)
    # .txt .md .rst .csv .json .yaml .toml .log — all UTF-8 text
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ── Core ingestion ────────────────────────────────────────────────────────────

def _connect() -> chromadb.ClientAPI:
    """Create a Chroma CloudClient using credentials from the environment."""
    return chromadb.CloudClient(
        api_key=os.getenv("CHROMA_API_KEY"),
        tenant=os.getenv("CHROMA_TENANT"),
        database=os.getenv("CHROMA_DATABASE"),
    )


def _chunk(text: str) -> list[str]:
    """Split text into non-empty paragraphs (double-newline delimited)."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _doc_id(text: str, source: str, index: int) -> str:
    """Deterministic ID keyed on (source, position, content) — unique per chunk,
    stable across re-ingestions of the same file."""
    key = f"{source}::{index}::{text}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def ingest(collection_name: str, text: str, source: str) -> None:
    client = _connect()
    collection = client.get_or_create_collection(collection_name)

    chunks = _chunk(text)
    if not chunks:
        print("No content found.")
        return

    ids = [_doc_id(c, source, i) for i, c in enumerate(chunks)]
    metadatas = [
        {"source": source, "ingested_at": datetime.now(timezone.utc).isoformat()}
        for _ in chunks
    ]

    collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)

    total = collection.count()
    print(f"Ingested {len(chunks)} chunk(s) into '{collection_name}' (source: {source})")
    print(f"Total documents in collection: {total}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ingest documents into a Chroma collection.")
    parser.add_argument("--collection", required=True, help="Chroma collection name")
    parser.add_argument("--file", help="Path to a file to ingest (.pdf .docx .html .txt .md …)")
    args = parser.parse_args()

    if args.file:
        text = _read_file(args.file)
        source = args.file
    else:
        text = sys.stdin.read()
        source = "stdin"

    ingest(args.collection, text, source)


if __name__ == "__main__":
    main()
