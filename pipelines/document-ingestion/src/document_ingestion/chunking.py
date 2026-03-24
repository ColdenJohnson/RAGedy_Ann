from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import dict_to_elements


@dataclass(frozen=True)
class ChunkResult:
    index: int
    location: str
    text: str
    metadata: dict[str, Any]


def build_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> list[ChunkResult]:
    if not element_dicts:
        return []

    elements = dict_to_elements(element_dicts)
    if not elements:
        return []

    chunked_elements = chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        overlap=overlap,
        overlap_all=overlap_all,
        multipage_sections=multipage_sections,
        combine_text_under_n_chars=combine_text_under_n_chars,
    )

    results: list[ChunkResult] = []
    for index, chunk in enumerate(chunked_elements, start=1):
        text = str(getattr(chunk, "text", "") or "").strip()
        if not text:
            continue

        chunk_metadata = getattr(chunk, "metadata", None)
        orig_elements = list(getattr(chunk_metadata, "orig_elements", None) or [])

        page_numbers = sorted(
            {
                int(page_number)
                for page_number in (
                    getattr(getattr(element, "metadata", None), "page_number", None)
                    for element in orig_elements
                )
                if page_number is not None
            }
        )
        section_titles = _unique_non_empty(
            _normalized_text(getattr(element, "text", ""))
            for element in orig_elements
            if _element_type(element) == "Title"
        )
        element_types = _unique_non_empty(_element_type(element) for element in orig_elements)
        languages = _unique_non_empty(
            language
            for element in orig_elements
            for language in (getattr(getattr(element, "metadata", None), "languages", None) or [])
        )

        results.append(
            ChunkResult(
                index=index,
                location=_build_location(index, page_numbers, section_titles),
                text=text,
                metadata={
                    "page_numbers": page_numbers,
                    "section_titles": section_titles,
                    "element_types": element_types,
                    "languages": languages,
                    "unstructured_element_count": len(orig_elements),
                },
            )
        )

    return results


def _build_location(index: int, page_numbers: list[int], section_titles: list[str]) -> str:
    parts = [f"chunk-{index:04d}"]
    if page_numbers:
        parts.append("pages=" + ",".join(str(page_number) for page_number in page_numbers))
    if section_titles:
        parts.append(f"section={section_titles[0][:80]}")
    return " | ".join(parts)


def _element_type(element: Any) -> str:
    category = getattr(element, "category", None)
    if isinstance(category, str) and category.strip():
        return category.strip()
    return type(element).__name__


def _normalized_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _unique_non_empty(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result
