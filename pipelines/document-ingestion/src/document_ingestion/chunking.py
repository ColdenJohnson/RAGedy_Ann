from __future__ import annotations

import html
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import dict_to_elements

TEXT_CHUNK_TYPE = "text"
TABLE_CHUNK_TYPE = "table"
FIGURE_CHUNK_TYPE = "figure"
_PPTX_WEAK_TEXT_MAX_CHARACTERS = 160
_PPTX_MAX_MERGED_SLIDES = 3

_NON_TEXT_ELEMENT_TYPES = {"Table", "Image", "Figure", "Picture", "PageBreak"}
_FIGURE_ELEMENT_TYPES = {"Image", "Figure", "Picture"}
_CAPTION_ELEMENT_TYPES = {"FigureCaption", "Caption"}
_CONTEXT_ELEMENT_TYPES = {
    "Title",
    "NarrativeText",
    "Text",
    "UncategorizedText",
    "ListItem",
    "Address",
    "EmailAddress",
}


@dataclass(frozen=True)
class ChunkResult:
    chunk_type: str
    source_order: int
    location: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ChunkBuildResult:
    chunks: list[ChunkResult]
    skipped_messages: list[str]


def build_document_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    doc_type: str,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> ChunkBuildResult:
    if not element_dicts:
        return ChunkBuildResult(chunks=[], skipped_messages=[])

    annotated_elements = [
        _annotate_source_order(element_dict, index)
        for index, element_dict in enumerate(element_dicts)
    ]

    normalized_doc_type = doc_type.strip().lower()
    if normalized_doc_type == "docx":
        chunks = _build_docx_text_chunks(
            annotated_elements,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            multipage_sections=multipage_sections,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )
        return ChunkBuildResult(chunks=chunks, skipped_messages=[])

    if normalized_doc_type == "pdf":
        text_chunks = _build_pdf_text_chunks(
            annotated_elements,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            multipage_sections=multipage_sections,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )
        table_chunks, table_skips = _build_table_chunks(annotated_elements, doc_type="pdf")
        figure_chunks, figure_skips = _build_figure_chunks(annotated_elements, doc_type="pdf")
        chunks = _sort_chunks([*text_chunks, *table_chunks, *figure_chunks])
        return ChunkBuildResult(chunks=chunks, skipped_messages=[*table_skips, *figure_skips])

    if normalized_doc_type == "pptx":
        slide_titles = _slide_titles(annotated_elements)
        text_chunks = _build_pptx_text_chunks(
            annotated_elements,
            slide_titles=slide_titles,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )
        text_chunks = _merge_weak_pptx_text_chunks(text_chunks)
        table_chunks, table_skips = _build_table_chunks(
            annotated_elements,
            doc_type="pptx",
            slide_titles=slide_titles,
        )
        figure_chunks, figure_skips = _build_figure_chunks(
            annotated_elements,
            doc_type="pptx",
            slide_titles=slide_titles,
        )
        chunks = _sort_chunks([*text_chunks, *table_chunks, *figure_chunks])
        return ChunkBuildResult(chunks=chunks, skipped_messages=[*table_skips, *figure_skips])

    raise ValueError(f"Unsupported document type: {doc_type}")


def _build_docx_text_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> list[ChunkResult]:
    return _build_text_chunks(
        _docx_text_elements(element_dicts),
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        overlap=overlap,
        overlap_all=overlap_all,
        multipage_sections=multipage_sections,
        combine_text_under_n_chars=combine_text_under_n_chars,
        location_builder=lambda index, total, page_numbers, section_titles: _build_default_text_location(
            index=index,
            page_numbers=page_numbers,
            section_titles=section_titles,
        ),
        chunk_metadata_builder=lambda _: {},
    )


def _build_pdf_text_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> list[ChunkResult]:
    return _build_text_chunks(
        _text_elements(element_dicts),
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        overlap=overlap,
        overlap_all=overlap_all,
        multipage_sections=multipage_sections,
        combine_text_under_n_chars=combine_text_under_n_chars,
        location_builder=lambda index, total, page_numbers, section_titles: _build_default_text_location(
            index=index,
            page_numbers=page_numbers,
            section_titles=section_titles,
        ),
        chunk_metadata_builder=lambda _: {},
    )


def _build_pptx_text_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    slide_titles: dict[int, str],
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    combine_text_under_n_chars: int,
) -> list[ChunkResult]:
    results: list[ChunkResult] = []
    for slide_number, slide_elements in _group_elements_by_container(_text_elements(element_dicts)).items():
        slide_title = slide_titles.get(slide_number)
        results.extend(
            _build_text_chunks(
                slide_elements,
                max_characters=max_characters,
                new_after_n_chars=new_after_n_chars,
                overlap=overlap,
                overlap_all=overlap_all,
                multipage_sections=False,
                combine_text_under_n_chars=combine_text_under_n_chars,
                location_builder=lambda index, total, page_numbers, section_titles, slide_number=slide_number: _build_slide_text_location(
                    slide_number=slide_number,
                    part_index=index,
                    part_count=total,
                ),
                chunk_metadata_builder=lambda metadata, slide_number=slide_number, slide_title=slide_title: _pptx_text_metadata(
                    metadata,
                    slide_number=slide_number,
                    slide_title=slide_title,
                ),
            )
        )
    return results


def _merge_weak_pptx_text_chunks(chunks: list[ChunkResult]) -> list[ChunkResult]:
    slide_groups = _group_pptx_text_chunks_by_slide(chunks)
    if len(slide_groups) < 2:
        return chunks

    merged_chunks: list[ChunkResult] = []
    group_index = 0
    while group_index < len(slide_groups):
        current_group = slide_groups[group_index]
        if not _is_weak_pptx_slide_group(current_group) or group_index + 1 >= len(slide_groups):
            merged_chunks.extend(current_group[1])
            group_index += 1
            continue

        merge_groups = [current_group]
        next_group_index = group_index + 1
        while next_group_index < len(slide_groups) and len(merge_groups) < _PPTX_MAX_MERGED_SLIDES:
            next_group = slide_groups[next_group_index]
            merge_groups.append(next_group)
            if not _is_weak_pptx_slide_group(next_group):
                break
            next_group_index += 1

        merged_chunks.extend(_merge_pptx_slide_groups(merge_groups))
        group_index += len(merge_groups)

    return merged_chunks


def _group_pptx_text_chunks_by_slide(
    chunks: list[ChunkResult],
) -> list[tuple[int, list[ChunkResult]]]:
    grouped: list[tuple[int, list[ChunkResult]]] = []
    current_slide_number: int | None = None
    current_chunks: list[ChunkResult] = []

    for chunk in chunks:
        slide_number = _as_int(chunk.metadata.get("slide_number"))
        if slide_number is None:
            return []

        if current_slide_number != slide_number:
            if current_chunks and current_slide_number is not None:
                grouped.append((current_slide_number, current_chunks))
            current_slide_number = slide_number
            current_chunks = [chunk]
            continue

        current_chunks.append(chunk)

    if current_chunks and current_slide_number is not None:
        grouped.append((current_slide_number, current_chunks))

    return grouped


def _is_weak_pptx_slide_group(slide_group: tuple[int, list[ChunkResult]]) -> bool:
    _, chunks = slide_group
    return len(_pptx_slide_group_text(chunks)) < _PPTX_WEAK_TEXT_MAX_CHARACTERS


def _pptx_slide_group_text(chunks: list[ChunkResult]) -> str:
    return "\n\n".join(chunk.text for chunk in chunks if chunk.text)


def _merge_pptx_slide_groups(
    slide_groups: list[tuple[int, list[ChunkResult]]],
) -> list[ChunkResult]:
    if len(slide_groups) <= 1:
        return [chunk for _, group_chunks in slide_groups for chunk in group_chunks]

    slide_numbers = [slide_number for slide_number, _ in slide_groups]
    target_chunks = slide_groups[-1][1]
    if not target_chunks:
        return [chunk for _, group_chunks in slide_groups for chunk in group_chunks]

    prefix_text = "\n\n".join(
        text
        for _, group_chunks in slide_groups[:-1]
        for text in [_pptx_slide_group_text(group_chunks)]
        if text
    )
    first_target_chunk = target_chunks[0]
    merged_text = "\n\n".join(text for text in (prefix_text, first_target_chunk.text) if text)
    merged_metadata = _merge_pptx_text_chunk_metadata(slide_groups, first_target_chunk.metadata)
    merged_source_order = min(
        chunk.source_order
        for _, group_chunks in slide_groups
        for chunk in group_chunks
    )

    merged_first_chunk = ChunkResult(
        chunk_type=TEXT_CHUNK_TYPE,
        source_order=merged_source_order,
        location=_build_merged_slide_text_location(
            slide_numbers=slide_numbers,
            target_part_count=len(target_chunks),
        ),
        text=merged_text,
        metadata=merged_metadata,
    )

    return [merged_first_chunk, *target_chunks[1:]]


def _merge_pptx_text_chunk_metadata(
    slide_groups: list[tuple[int, list[ChunkResult]]],
    base_metadata: dict[str, Any],
) -> dict[str, Any]:
    slide_numbers = [slide_number for slide_number, _ in slide_groups]
    merged_metadata = dict(base_metadata)
    merged_metadata["page_numbers"] = slide_numbers
    merged_metadata["section_titles"] = _unique_non_empty(
        title
        for _, group_chunks in slide_groups
        for chunk in group_chunks
        for title in chunk.metadata.get("section_titles", [])
    )
    merged_metadata["element_types"] = _unique_non_empty(
        element_type
        for _, group_chunks in slide_groups
        for chunk in group_chunks
        for element_type in chunk.metadata.get("element_types", [])
    )
    merged_metadata["languages"] = _unique_non_empty(
        language
        for _, group_chunks in slide_groups
        for chunk in group_chunks
        for language in chunk.metadata.get("languages", [])
    )
    merged_metadata["unstructured_element_count"] = sum(
        _as_int(chunk.metadata.get("unstructured_element_count")) or 0
        for _, group_chunks in slide_groups
        for chunk in group_chunks
    )
    merged_metadata["slide_numbers"] = slide_numbers
    merged_metadata["slide_titles"] = _unique_non_empty(
        chunk.metadata.get("slide_title")
        for _, group_chunks in slide_groups
        for chunk in group_chunks
    )
    merged_metadata["merged_slide_count"] = len(slide_numbers)
    return merged_metadata


def _build_text_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
    location_builder: Callable[[int, int, list[int], list[str]], str],
    chunk_metadata_builder: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[ChunkResult]:
    if not element_dicts:
        return []

    annotated_dicts = [_preserve_source_order(element_dict, index) for index, element_dict in enumerate(element_dicts)]
    elements = dict_to_elements(annotated_dicts)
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

    interim_chunks: list[dict[str, Any]] = []
    for chunk in chunked_elements:
        text = _normalized_text(getattr(chunk, "text", ""))
        if not text:
            continue

        chunk_metadata = getattr(chunk, "metadata", None)
        orig_elements = list(getattr(chunk_metadata, "orig_elements", None) or [])

        page_numbers = sorted(
            {
                page_number
                for element in orig_elements
                for page_number in [_page_number_from_metadata(getattr(element, "metadata", None))]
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
        source_orders = sorted(
            {
                int(source_order)
                for element in orig_elements
                for source_order in [getattr(getattr(element, "metadata", None), "rag_source_order", None)]
                if source_order is not None
            }
        )

        metadata = {
            "page_numbers": page_numbers,
            "section_titles": section_titles,
            "element_types": element_types,
            "languages": languages,
            "unstructured_element_count": len(orig_elements),
            "unstructured_element_type": "CompositeElement",
        }
        metadata.update(chunk_metadata_builder(metadata))

        interim_chunks.append(
            {
                "source_order": source_orders[0] if source_orders else len(interim_chunks),
                "page_numbers": page_numbers,
                "section_titles": section_titles,
                "text": text,
                "metadata": metadata,
            }
        )

    results: list[ChunkResult] = []
    total_chunks = len(interim_chunks)
    for index, item in enumerate(interim_chunks, start=1):
        results.append(
            ChunkResult(
                chunk_type=TEXT_CHUNK_TYPE,
                source_order=int(item["source_order"]),
                location=location_builder(
                    index,
                    total_chunks,
                    list(item["page_numbers"]),
                    list(item["section_titles"]),
                ),
                text=str(item["text"]),
                metadata=dict(item["metadata"]),
            )
        )

    return results


def _build_table_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    doc_type: str,
    slide_titles: dict[int, str] | None = None,
) -> tuple[list[ChunkResult], list[str]]:
    container_counts: defaultdict[int, int] = defaultdict(int)
    chunks: list[ChunkResult] = []
    skipped_messages: list[str] = []
    for source_order, element_dict in enumerate(element_dicts):
        element_type = _element_type_from_dict(element_dict)
        if element_type != "Table":
            continue

        container_number = _container_number(element_dict)
        container_counts[container_number] += 1
        ordinal = container_counts[container_number]

        element_metadata = _metadata_dict(element_dict)
        raw_table_html = element_metadata.get("text_as_html")
        table_html = str(raw_table_html).strip() if raw_table_html else ""
        plain_text = _normalized_text(element_dict.get("text"))
        if not plain_text and table_html:
            plain_text = _text_from_html(table_html)

        if not plain_text:
            skipped_messages.append(
                f"Skipped table chunk at {_build_structured_location(doc_type, container_number, TABLE_CHUNK_TYPE, ordinal)}: no searchable text",
            )
            continue

        metadata = {
            "unstructured_element_type": element_type,
        }
        if table_html:
            metadata["table_html"] = table_html

        parent_context = _parent_context(element_dicts, source_order, doc_type=doc_type, slide_titles=slide_titles)
        if parent_context:
            metadata["parent_context"] = parent_context

        if doc_type == "pdf":
            metadata["page_number"] = container_number
        else:
            metadata["slide_number"] = container_number
            slide_title = (slide_titles or {}).get(container_number)
            if slide_title:
                metadata["slide_title"] = slide_title

        chunks.append(
            ChunkResult(
                chunk_type=TABLE_CHUNK_TYPE,
                source_order=source_order,
                location=_build_structured_location(doc_type, container_number, TABLE_CHUNK_TYPE, ordinal),
                text=plain_text,
                metadata=metadata,
            )
        )

    return chunks, skipped_messages


def _build_figure_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    doc_type: str,
    slide_titles: dict[int, str] | None = None,
) -> tuple[list[ChunkResult], list[str]]:
    container_counts: defaultdict[int, int] = defaultdict(int)
    chunks: list[ChunkResult] = []
    skipped_messages: list[str] = []
    for source_order, element_dict in enumerate(element_dicts):
        element_type = _element_type_from_dict(element_dict)
        if element_type not in _FIGURE_ELEMENT_TYPES:
            continue

        container_number = _container_number(element_dict)
        container_counts[container_number] += 1
        ordinal = container_counts[container_number]

        caption_text = _figure_caption_text(element_dicts, source_order)
        own_text = _normalized_text(element_dict.get("text"))
        parent_context = _parent_context(element_dicts, source_order, doc_type=doc_type, slide_titles=slide_titles)
        figure_text = "\n\n".join(
            _unique_non_empty(
                [caption_text, own_text, parent_context]
            )
        )

        location = _build_structured_location(doc_type, container_number, FIGURE_CHUNK_TYPE, ordinal)
        if not figure_text:
            skipped_messages.append(
                f"Skipped figure chunk at {location}: no searchable text",
            )
            continue

        metadata = {
            "unstructured_element_type": element_type,
        }
        if parent_context:
            metadata["parent_context"] = parent_context

        if doc_type == "pdf":
            metadata["page_number"] = container_number
        else:
            metadata["slide_number"] = container_number
            slide_title = (slide_titles or {}).get(container_number)
            if slide_title:
                metadata["slide_title"] = slide_title

        chunks.append(
            ChunkResult(
                chunk_type=FIGURE_CHUNK_TYPE,
                source_order=source_order,
                location=location,
                text=figure_text,
                metadata=metadata,
            )
        )

    return chunks, skipped_messages


def _sort_chunks(chunks: list[ChunkResult]) -> list[ChunkResult]:
    return sorted(chunks, key=lambda chunk: (chunk.source_order, _chunk_type_rank(chunk.chunk_type), chunk.location))


def _chunk_type_rank(chunk_type: str) -> int:
    if chunk_type == TEXT_CHUNK_TYPE:
        return 0
    if chunk_type == TABLE_CHUNK_TYPE:
        return 1
    if chunk_type == FIGURE_CHUNK_TYPE:
        return 2
    return 9


def _text_elements(element_dicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        element_dict
        for element_dict in element_dicts
        if _element_type_from_dict(element_dict) not in _NON_TEXT_ELEMENT_TYPES
        and _normalized_text(element_dict.get("text"))
    ]


def _docx_text_elements(element_dicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        element_dict
        for element_dict in element_dicts
        if _element_type_from_dict(element_dict) != "PageBreak"
        and _normalized_text(element_dict.get("text"))
    ]


def _slide_titles(element_dicts: list[dict[str, Any]]) -> dict[int, str]:
    slide_titles: dict[int, str] = {}
    for element_dict in element_dicts:
        if _element_type_from_dict(element_dict) != "Title":
            continue
        slide_number = _container_number(element_dict)
        title = _normalized_text(element_dict.get("text"))
        if slide_number not in slide_titles and title:
            slide_titles[slide_number] = title
    return slide_titles


def _group_elements_by_container(element_dicts: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for element_dict in element_dicts:
        grouped[_container_number(element_dict)].append(element_dict)
    return dict(sorted(grouped.items(), key=lambda item: item[0]))


def _annotate_source_order(element_dict: dict[str, Any], source_order: int) -> dict[str, Any]:
    metadata = _metadata_dict(element_dict)
    return {
        **element_dict,
        "metadata": {
            **metadata,
            "rag_source_order": source_order,
        },
    }


def _preserve_source_order(element_dict: dict[str, Any], fallback_source_order: int) -> dict[str, Any]:
    metadata = _metadata_dict(element_dict)
    if metadata.get("rag_source_order") is not None:
        return {
            **element_dict,
            "metadata": dict(metadata),
        }
    return _annotate_source_order(element_dict, fallback_source_order)


def _container_number(element_dict: dict[str, Any]) -> int:
    return _page_number_from_metadata(_metadata_dict(element_dict)) or 0


def _page_number_from_metadata(metadata: Any) -> int | None:
    if metadata is None:
        return None
    if isinstance(metadata, dict):
        value = metadata.get("page_number")
    else:
        value = getattr(metadata, "page_number", None)
    return _as_int(value)


def _pptx_text_metadata(metadata: dict[str, Any], *, slide_number: int, slide_title: str | None) -> dict[str, Any]:
    enriched = {
        **metadata,
        "slide_number": slide_number,
    }
    if slide_title:
        enriched["slide_title"] = slide_title
    return enriched


def _figure_caption_text(element_dicts: list[dict[str, Any]], source_order: int) -> str | None:
    anchor_container = _container_number(element_dicts[source_order])
    captions: list[str] = []
    for distance in range(1, 3):
        for neighbor_index in (source_order - distance, source_order + distance):
            if neighbor_index < 0 or neighbor_index >= len(element_dicts):
                continue
            neighbor = element_dicts[neighbor_index]
            if _container_number(neighbor) != anchor_container:
                continue
            if _element_type_from_dict(neighbor) not in _CAPTION_ELEMENT_TYPES:
                continue
            captions.append(_normalized_text(neighbor.get("text")))
    unique_captions = _unique_non_empty(captions)
    return "\n".join(unique_captions) if unique_captions else None


def _parent_context(
    element_dicts: list[dict[str, Any]],
    source_order: int,
    *,
    doc_type: str,
    slide_titles: dict[int, str] | None = None,
) -> str | None:
    anchor = element_dicts[source_order]
    anchor_container = _container_number(anchor)
    context_parts: list[str] = []

    if doc_type == "pptx":
        slide_title = (slide_titles or {}).get(anchor_container)
        if slide_title:
            context_parts.append(slide_title)

    for distance in range(1, 4):
        for neighbor_index in (source_order - distance, source_order + distance):
            if neighbor_index < 0 or neighbor_index >= len(element_dicts):
                continue
            neighbor = element_dicts[neighbor_index]
            if _container_number(neighbor) != anchor_container:
                continue
            if _element_type_from_dict(neighbor) not in _CONTEXT_ELEMENT_TYPES:
                continue
            context_parts.append(_normalized_text(neighbor.get("text")))

    unique_parts = _unique_non_empty(context_parts)
    return "\n".join(unique_parts) if unique_parts else None


def _build_default_text_location(index: int, page_numbers: list[int], section_titles: list[str]) -> str:
    parts = [f"chunk-{index:04d}"]
    if page_numbers:
        parts.append("pages=" + ",".join(str(page_number) for page_number in page_numbers))
    if section_titles:
        parts.append(f"section={section_titles[0][:80]}")
    return " | ".join(parts)


def _build_slide_text_location(*, slide_number: int, part_index: int, part_count: int) -> str:
    base = f"slide-{slide_number:04d}"
    if part_count <= 1:
        return base
    return f"{base} | part-{part_index:04d}"


def _build_merged_slide_text_location(*, slide_numbers: list[int], target_part_count: int) -> str:
    start_slide = slide_numbers[0]
    end_slide = slide_numbers[-1]
    base = f"slides-{start_slide:04d}-{end_slide:04d}"
    if target_part_count <= 1:
        return base
    return f"{base} | part-0001"


def _build_structured_location(doc_type: str, container_number: int, chunk_type: str, ordinal: int) -> str:
    container_prefix = "page" if doc_type == "pdf" else "slide"
    return f"{container_prefix}-{container_number:04d} | {chunk_type}-{ordinal:04d}"


def _element_type(element: Any) -> str:
    category = getattr(element, "category", None)
    if isinstance(category, str) and category.strip():
        return category.strip()
    return type(element).__name__


def _element_type_from_dict(element_dict: dict[str, Any]) -> str:
    for key in ("type", "category"):
        value = element_dict.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _metadata_dict(element_dict: dict[str, Any]) -> dict[str, Any]:
    metadata = element_dict.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _text_from_html(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(raw_html))
    return _normalized_text(text)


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


def _as_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None
