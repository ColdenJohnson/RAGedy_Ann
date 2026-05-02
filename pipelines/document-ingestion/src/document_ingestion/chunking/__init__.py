from __future__ import annotations

from typing import Any

from ._docx import build_docx_chunks
from ._pdf import build_pdf_chunks
from ._pptx import build_pptx_chunks
from ._shared import ChunkBuildResult, ChunkResult, _annotate_source_order

__all__ = ["build_document_chunks", "ChunkResult", "ChunkBuildResult"]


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
        return build_docx_chunks(
            annotated_elements,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            multipage_sections=multipage_sections,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )

    if normalized_doc_type == "pdf":
        return build_pdf_chunks(
            annotated_elements,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            multipage_sections=multipage_sections,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )

    if normalized_doc_type == "pptx":
        return build_pptx_chunks(
            annotated_elements,
            max_characters=max_characters,
            new_after_n_chars=new_after_n_chars,
            overlap=overlap,
            overlap_all=overlap_all,
            combine_text_under_n_chars=combine_text_under_n_chars,
        )

    raise ValueError(f"Unsupported document type: {doc_type}")
