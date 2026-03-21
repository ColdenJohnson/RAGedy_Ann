from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    index: int
    location: str
    text: str


def split_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_index = 0

    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            split_candidates = (
                normalized.rfind("\n\n", start, end),
                normalized.rfind("\n", start, end),
                normalized.rfind(" ", start, end),
            )
            split_at = max(split_candidates)
            if split_at > start + (chunk_size // 2):
                end = split_at

        chunk_text = normalized[start:end].strip()
        if chunk_text:
            chunk_index += 1
            chunks.append(
                TextChunk(
                    index=chunk_index,
                    location=f"chunk-{chunk_index}",
                    text=chunk_text,
                )
            )

        if end >= len(normalized):
            break

        start = max(0, end - chunk_overlap)

    return chunks
