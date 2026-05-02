from __future__ import annotations

from typing import Any

from ._shared import (
    ChunkBuildResult,
    _build_default_text_location,
    _build_figure_chunks,
    _build_table_chunks,
    _build_text_chunks,
    _sort_chunks,
    _text_elements,
)


def build_pdf_chunks(
    element_dicts: list[dict[str, Any]],
    *,
    max_characters: int,
    new_after_n_chars: int,
    overlap: int,
    overlap_all: bool,
    multipage_sections: bool,
    combine_text_under_n_chars: int,
) -> ChunkBuildResult:
    text_chunks = _build_text_chunks(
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
    table_chunks, table_skips = _build_table_chunks(element_dicts, doc_type="pdf")
    figure_chunks, figure_skips = _build_figure_chunks(element_dicts, doc_type="pdf")
    chunks = _sort_chunks([*text_chunks, *table_chunks, *figure_chunks])
    return ChunkBuildResult(chunks=chunks, skipped_messages=[*table_skips, *figure_skips])
