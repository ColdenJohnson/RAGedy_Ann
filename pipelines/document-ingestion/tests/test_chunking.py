from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from document_ingestion.chunking import build_document_chunks


@dataclass
class FakeMetadata:
    page_number: int | None = None
    languages: list[str] | None = None
    orig_elements: list[Any] | None = None
    rag_source_order: int | None = None


@dataclass
class FakeElement:
    text: str
    category: str
    metadata: FakeMetadata


@dataclass
class FakeChunk:
    text: str
    metadata: FakeMetadata


def _fake_dict_to_elements(element_dicts: list[dict[str, Any]]) -> list[FakeElement]:
    elements: list[FakeElement] = []
    for element_dict in element_dicts:
        raw_metadata = element_dict.get("metadata") if isinstance(element_dict.get("metadata"), dict) else {}
        elements.append(
            FakeElement(
                text=str(element_dict.get("text") or ""),
                category=str(element_dict.get("type") or element_dict.get("category") or ""),
                metadata=FakeMetadata(
                    page_number=raw_metadata.get("page_number"),
                    languages=raw_metadata.get("languages"),
                    rag_source_order=raw_metadata.get("rag_source_order"),
                ),
            )
        )
    return elements


class ChunkingTests(unittest.TestCase):
    def test_pdf_chunks_include_text_table_and_figure(self) -> None:
        element_dicts = [
            {"type": "Title", "text": "Quarterly Results", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Revenue increased year over year.", "metadata": {"page_number": 1}},
            {
                "type": "Table",
                "text": "Q1 100 Q2 120",
                "metadata": {
                    "page_number": 1,
                    "text_as_html": "<table><tr><td>Q1</td><td>100</td></tr></table>",
                },
            },
            {"type": "Image", "text": "", "metadata": {"page_number": 1}},
            {"type": "FigureCaption", "text": "Figure 1. Revenue chart", "metadata": {"page_number": 1}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking.chunk_by_title",
                return_value=[
                    FakeChunk(
                        text="Quarterly Results Revenue increased year over year.",
                        metadata=FakeMetadata(
                            orig_elements=_fake_dict_to_elements(element_dicts[:2]),
                        ),
                    )
                ],
            ):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pdf",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual([chunk.chunk_type for chunk in result.chunks], ["text", "table", "figure"])
        self.assertEqual(result.chunks[1].location, "page-0001 | table-0001")
        self.assertEqual(result.chunks[2].location, "page-0001 | figure-0001")
        self.assertIn("Figure 1. Revenue chart", result.chunks[2].text)
        self.assertEqual(
            result.chunks[1].metadata["table_html"],
            "<table><tr><td>Q1</td><td>100</td></tr></table>",
        )
        self.assertEqual(result.skipped_messages, [])

    def test_pptx_text_chunks_are_grouped_by_slide(self) -> None:
        first_slide_text = " ".join(["Alpha"] * 40)
        second_slide_text = " ".join(["Beta"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": first_slide_text, "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": second_slide_text, "metadata": {"page_number": 2}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking.chunk_by_title",
                side_effect=lambda elements, **_: [
                    FakeChunk(
                        text=" ".join(element.text for element in elements),
                        metadata=FakeMetadata(orig_elements=list(elements)),
                    )
                ],
            ) as mock_chunk_by_title:
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual(mock_chunk_by_title.call_count, 2)
        self.assertEqual([chunk.location for chunk in result.chunks], ["slide-0001", "slide-0002"])

    def test_dense_pptx_slide_splits_within_slide_only(self) -> None:
        alpha_text = " ".join(["Alpha"] * 20)
        bravo_text = " ".join(["Bravo"] * 20)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": alpha_text, "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": bravo_text, "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": "Charlie", "metadata": {"page_number": 2}},
        ]

        call_count = 0

        def fake_chunk_by_title(elements: list[FakeElement], **_: Any) -> list[FakeChunk]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [
                    FakeChunk(
                        text=f"Slide One {alpha_text}",
                        metadata=FakeMetadata(orig_elements=list(elements[:2])),
                    ),
                    FakeChunk(
                        text=bravo_text,
                        metadata=FakeMetadata(orig_elements=list(elements[2:])),
                    ),
                ]
            return [
                FakeChunk(
                    text=" ".join(element.text for element in elements),
                    metadata=FakeMetadata(orig_elements=list(elements)),
                )
            ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking.chunk_by_title", side_effect=fake_chunk_by_title):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual(
            [chunk.location for chunk in result.chunks],
            [
                "slide-0001 | part-0001",
                "slide-0001 | part-0002",
                "slide-0002",
            ],
        )

    def test_weak_pptx_slide_merges_forward(self) -> None:
        strong_text = " ".join(["Bravo"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 2}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking.chunk_by_title",
                side_effect=lambda elements, **_: [
                    FakeChunk(
                        text=" ".join(element.text for element in elements),
                        metadata=FakeMetadata(orig_elements=list(elements)),
                    )
                ],
            ):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual([chunk.location for chunk in result.chunks], ["slides-0001-0002"])
        self.assertIn("Slide One Alpha", result.chunks[0].text)
        self.assertIn(strong_text, result.chunks[0].text)
        self.assertEqual(result.chunks[0].metadata["slide_numbers"], [1, 2])
        self.assertEqual(result.chunks[0].metadata["merged_slide_count"], 2)

    def test_consecutive_weak_pptx_slides_merge_up_to_three_slides(self) -> None:
        strong_text = " ".join(["Charlie"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": "Beta", "metadata": {"page_number": 2}},
            {"type": "Title", "text": "Slide Three", "metadata": {"page_number": 3}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 3}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking.chunk_by_title",
                side_effect=lambda elements, **_: [
                    FakeChunk(
                        text=" ".join(element.text for element in elements),
                        metadata=FakeMetadata(orig_elements=list(elements)),
                    )
                ],
            ):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual([chunk.location for chunk in result.chunks], ["slides-0001-0003"])
        self.assertEqual(result.chunks[0].metadata["slide_numbers"], [1, 2, 3])
        self.assertEqual(result.chunks[0].metadata["merged_slide_count"], 3)

    def test_weak_trailing_pptx_slide_is_left_alone(self) -> None:
        strong_text = " ".join(["Alpha"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": "Beta", "metadata": {"page_number": 2}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking.chunk_by_title",
                side_effect=lambda elements, **_: [
                    FakeChunk(
                        text=" ".join(element.text for element in elements),
                        metadata=FakeMetadata(orig_elements=list(elements)),
                    )
                ],
            ):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual([chunk.location for chunk in result.chunks], ["slide-0001", "slide-0002"])

    def test_weak_pptx_slide_merges_into_first_chunk_of_next_slide(self) -> None:
        strong_text = " ".join(["Bravo"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 2}},
        ]

        call_count = 0

        def fake_chunk_by_title(elements: list[FakeElement], **_: Any) -> list[FakeChunk]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [
                    FakeChunk(
                        text=" ".join(element.text for element in elements),
                        metadata=FakeMetadata(orig_elements=list(elements)),
                    )
                ]
            return [
                FakeChunk(
                    text="Slide Two first part",
                    metadata=FakeMetadata(orig_elements=list(elements[:1])),
                ),
                FakeChunk(
                    text="Slide Two second part",
                    metadata=FakeMetadata(orig_elements=list(elements[1:])),
                ),
            ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking.chunk_by_title", side_effect=fake_chunk_by_title):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pptx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual(
            [chunk.location for chunk in result.chunks],
            ["slides-0001-0002 | part-0001", "slide-0002 | part-0002"],
        )
        self.assertIn("Slide One Alpha", result.chunks[0].text)
        self.assertIn("Slide Two first part", result.chunks[0].text)
        self.assertEqual(result.chunks[1].text, "Slide Two second part")

    def test_pdf_figure_without_text_is_skipped(self) -> None:
        element_dicts = [
            {"type": "Image", "text": "", "metadata": {"page_number": 1}},
        ]

        with patch("document_ingestion.chunking.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking.chunk_by_title", return_value=[]):
                result = build_document_chunks(
                    element_dicts,
                    doc_type="pdf",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        self.assertEqual(result.chunks, [])
        self.assertEqual(
            result.skipped_messages,
            ["Skipped figure chunk at page-0001 | figure-0001: no searchable text"],
        )


if __name__ == "__main__":
    unittest.main()
