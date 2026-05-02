from __future__ import annotations

from collections import defaultdict
from typing import Any

from ._shared import (
    ChunkBuildResult,
    ChunkResult,
    TEXT_CHUNK_TYPE,
    _as_int,
    _build_figure_chunks,
    _build_table_chunks,
    _build_text_chunks,
    _container_number,
    _element_type_from_dict,
    _normalized_text,
    _sort_chunks,
    _text_elements,
    _unique_non_empty,
)

_PPTX_WEAK_TEXT_MAX_CHARACTERS = 160
_PPTX_MAX_MERGED_SLIDES = 3


def build_pptx_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    combine_text_under_n_chars: int,
) -> ChunkBuildResult:
    slide_titles = _slide_titles(element_dicts)
    text_chunks = _build_pptx_text_chunks(
        element_dicts,
        slide_titles=slide_titles,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        overlap=overlap,
        overlap_all=overlap_all,
        combine_text_under_n_chars=combine_text_under_n_chars,
    )
    text_chunks = _merge_weak_pptx_text_chunks(text_chunks)
    table_chunks, table_skips = _build_table_chunks(
        element_dicts,
        doc_type="pptx",
        slide_titles=slide_titles,
    )
    figure_chunks, figure_skips = _build_figure_chunks(
        element_dicts,
        doc_type="pptx",
        slide_titles=slide_titles,
    )
    chunks = _sort_chunks([*text_chunks, *table_chunks, *figure_chunks])
    return ChunkBuildResult(chunks=chunks, skipped_messages=[*table_skips, *figure_skips])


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


def _pptx_text_metadata(metadata: dict[str, Any], *, slide_number: int, slide_title: str | None) -> dict[str, Any]:
    enriched = {
        **metadata,
        "slide_number": slide_number,
    }
    if slide_title:
        enriched["slide_title"] = slide_title
    return enriched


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
