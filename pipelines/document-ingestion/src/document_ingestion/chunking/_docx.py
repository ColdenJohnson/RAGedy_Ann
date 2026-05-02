from __future__ import annotations

from typing import Any

from ._shared import (
    ChunkBuildResult,
    _build_default_text_location,
    _build_text_chunks,
    _element_type_from_dict,
    _normalized_text,
)


def build_docx_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> ChunkBuildResult:
    text_elements = [
        e for e in element_dicts
        if _element_type_from_dict(e) != "PageBreak" and _normalized_text(e.get("text"))
    ]
    chunks = _build_text_chunks(
        text_elements,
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
    return ChunkBuildResult(chunks=chunks, skipped_messages=[])
