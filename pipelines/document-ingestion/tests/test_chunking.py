from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from document_ingestion.chunking import build_document_chunks

_DEFAULTS = dict(
    max_characters=1200,
    new_after_n_chars=1000,
    overlap=150,
    overlap_all=False,
    multipage_sections=True,
    combine_text_under_n_chars=0,
)

_PATCH_DICT = "document_ingestion.chunking._shared.dict_to_elements"
_PATCH_CHUNK = "document_ingestion.chunking._shared.chunk_by_title"


@dataclass
class FakeMetadata:
    page_number: int | None = None
    languages: list[str] = field(default_factory=list)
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
                metadata=FakeMetadata(page_number=raw_metadata.get("page_number")),
            )
        )
    return elements


def _one_chunk_per_call(elements: list[FakeElement], **_: Any) -> list[FakeChunk]:
    return [FakeChunk(
        text=" ".join(e.text for e in elements),
        metadata=FakeMetadata(orig_elements=list(elements)),
    )]


class ChunkingTests(unittest.TestCase):

    def _build(self, element_dicts: list[dict[str, Any]], doc_type: str, **overrides: Any):
        return build_document_chunks(element_dicts, doc_type=doc_type, **{**_DEFAULTS, **overrides})

    def _capture_received(self) -> tuple[list[dict[str, Any]], Any]:
        """Returns (received_list, patch_kwargs) for inspecting what reaches dict_to_elements."""
        received: list[dict[str, Any]] = []

        def capture(dicts: list[dict[str, Any]]) -> list[FakeElement]:
            received.extend(dicts)
            return _fake_dict_to_elements(dicts)

        return received, {"side_effect": capture}

    # ------------------------------------------------------------------ DOCX --

    def test_docx_element_filtering(self) -> None:
        """PageBreak is excluded; Table passes through (no separate table chunks in DOCX)."""
        element_dicts = [
            {"type": "NarrativeText", "text": "Text.", "metadata": {"page_number": 1}},
            {"type": "PageBreak", "text": "", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Col A Col B", "metadata": {"page_number": 1}},
        ]
        received, capture_kwargs = self._capture_received()

        with patch(_PATCH_DICT, **capture_kwargs):
            with patch(_PATCH_CHUNK, return_value=[]):
                self._build(element_dicts, "docx")

        passed_types = [d.get("type") for d in received]
        self.assertNotIn("PageBreak", passed_types)
        self.assertIn("Table", passed_types)

    # ------------------------------------------------------------------ PDF ---

    def test_pdf_chunks_include_text_table_and_figure(self) -> None:
        element_dicts = [
            {"type": "Title", "text": "Quarterly Results", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Revenue increased year over year.", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Q1 100 Q2 120", "metadata": {"page_number": 1, "text_as_html": "<table><tr><td>Q1</td><td>100</td></tr></table>"}},
            {"type": "Image", "text": "", "metadata": {"page_number": 1}},
            {"type": "FigureCaption", "text": "Figure 1. Revenue chart", "metadata": {"page_number": 1}},
        ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, return_value=[FakeChunk(
                text="Quarterly Results Revenue increased year over year.",
                metadata=FakeMetadata(orig_elements=_fake_dict_to_elements(element_dicts[:2])),
            )]):
                result = self._build(element_dicts, "pdf")

        self.assertEqual([c.chunk_type for c in result.chunks], ["text", "table", "figure"])
        self.assertEqual(result.chunks[1].location, "page-0001 | table-0001")
        self.assertEqual(result.chunks[1].metadata["table_html"], "<table><tr><td>Q1</td><td>100</td></tr></table>")
        self.assertIn("Figure 1. Revenue chart", result.chunks[2].text)

    def test_pdf_table_and_image_excluded_from_text_chunks(self) -> None:
        """Table/Image go to their own chunk builders, not through chunk_by_title."""
        element_dicts = [
            {"type": "NarrativeText", "text": "Intro.", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Col A Col B", "metadata": {"page_number": 1}},
            {"type": "Image", "text": "diagram", "metadata": {"page_number": 1}},
        ]
        received, capture_kwargs = self._capture_received()

        with patch(_PATCH_DICT, **capture_kwargs):
            with patch(_PATCH_CHUNK, return_value=[]):
                self._build(element_dicts, "pdf")

        passed_types = [d.get("type") for d in received]
        self.assertNotIn("Table", passed_types)
        self.assertNotIn("Image", passed_types)
        self.assertIn("NarrativeText", passed_types)

    def test_pdf_multiple_tables_on_same_page_get_distinct_ordinals(self) -> None:
        element_dicts = [
            {"type": "Table", "text": "First table", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Second table", "metadata": {"page_number": 1}},
        ]

        with patch(_PATCH_DICT, return_value=[]):
            with patch(_PATCH_CHUNK, return_value=[]):
                result = self._build(element_dicts, "pdf")

        locations = [c.location for c in result.chunks if c.chunk_type == "table"]
        self.assertEqual(locations, ["page-0001 | table-0001", "page-0001 | table-0002"])

    def test_pdf_empty_table_and_figure_produce_skip_messages(self) -> None:
        element_dicts = [
            {"type": "Table", "text": "", "metadata": {"page_number": 1}},
            {"type": "Image", "text": "", "metadata": {"page_number": 2}},
        ]

        with patch(_PATCH_DICT, return_value=[]):
            with patch(_PATCH_CHUNK, return_value=[]):
                result = self._build(element_dicts, "pdf")

        self.assertEqual(result.chunks, [])
        self.assertEqual(result.skipped_messages, [
            "Skipped table chunk at page-0001 | table-0001: no searchable text",
            "Skipped figure chunk at page-0002 | figure-0001: no searchable text",
        ])

    # ------------------------------------------------------------------ PPTX --

    def test_pptx_text_chunks_are_grouped_by_slide(self) -> None:
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": " ".join(["Alpha"] * 40), "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": " ".join(["Beta"] * 40), "metadata": {"page_number": 2}},
        ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=_one_chunk_per_call):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], ["slide-0001", "slide-0002"])

    def test_pptx_dense_slide_produces_part_locations(self) -> None:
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

        def two_chunks_first_slide(elements: list[FakeElement], **_: Any) -> list[FakeChunk]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [
                    FakeChunk(text=f"Slide One {alpha_text}", metadata=FakeMetadata(orig_elements=list(elements[:2]))),
                    FakeChunk(text=bravo_text, metadata=FakeMetadata(orig_elements=list(elements[2:]))),
                ]
            return _one_chunk_per_call(elements)

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=two_chunks_first_slide):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], [
            "slide-0001 | part-0001",
            "slide-0001 | part-0002",
            "slide-0002",
        ])

    def test_pptx_weak_slide_merges_into_next(self) -> None:
        strong_text = " ".join(["Bravo"] * 40)
        element_dicts = [
            {"type": "Title", "text": "Slide One", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "Title", "text": "Slide Two", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 2}},
        ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=_one_chunk_per_call):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], ["slides-0001-0002"])
        self.assertIn("Alpha", result.chunks[0].text)
        self.assertIn(strong_text, result.chunks[0].text)
        self.assertEqual(result.chunks[0].metadata["slide_numbers"], [1, 2])
        self.assertEqual(result.chunks[0].metadata["merged_slide_count"], 2)

    def test_pptx_consecutive_weak_slides_merge_up_to_three(self) -> None:
        strong_text = " ".join(["Charlie"] * 40)
        element_dicts = [
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Beta", "metadata": {"page_number": 2}},
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 3}},
        ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=_one_chunk_per_call):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], ["slides-0001-0003"])
        self.assertEqual(result.chunks[0].metadata["merged_slide_count"], 3)

    def test_pptx_weak_trailing_slide_is_not_merged(self) -> None:
        strong_text = " ".join(["Alpha"] * 40)
        element_dicts = [
            {"type": "NarrativeText", "text": strong_text, "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "Beta", "metadata": {"page_number": 2}},
        ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=_one_chunk_per_call):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], ["slide-0001", "slide-0002"])

    def test_pptx_weak_slide_merges_into_first_part_of_multi_part_next_slide(self) -> None:
        element_dicts = [
            {"type": "NarrativeText", "text": "Alpha", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": " ".join(["Bravo"] * 40), "metadata": {"page_number": 2}},
        ]
        call_count = 0

        def multi_part_second_slide(elements: list[FakeElement], **_: Any) -> list[FakeChunk]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _one_chunk_per_call(elements)
            return [
                FakeChunk(text="Slide Two first part", metadata=FakeMetadata(orig_elements=list(elements[:1]))),
                FakeChunk(text="Slide Two second part", metadata=FakeMetadata(orig_elements=list(elements[1:]))),
            ]

        with patch(_PATCH_DICT, side_effect=_fake_dict_to_elements):
            with patch(_PATCH_CHUNK, side_effect=multi_part_second_slide):
                result = self._build(element_dicts, "pptx")

        self.assertEqual([c.location for c in result.chunks], ["slides-0001-0002 | part-0001", "slide-0002 | part-0002"])
        self.assertIn("Alpha", result.chunks[0].text)
        self.assertIn("Slide Two first part", result.chunks[0].text)

    def test_pptx_table_chunk_carries_slide_metadata(self) -> None:
        element_dicts = [
            {"type": "Title", "text": "Budget Overview", "metadata": {"page_number": 3}},
            {"type": "Table", "text": "Dept Cost", "metadata": {"page_number": 3}},
        ]

        with patch(_PATCH_DICT, return_value=[]):
            with patch(_PATCH_CHUNK, return_value=[]):
                result = self._build(element_dicts, "pptx")

        table_chunks = [c for c in result.chunks if c.chunk_type == "table"]
        self.assertEqual(table_chunks[0].location, "slide-0003 | table-0001")
        self.assertEqual(table_chunks[0].metadata["slide_number"], 3)
        self.assertEqual(table_chunks[0].metadata["slide_title"], "Budget Overview")

    # ----------------------------------------------------------- dispatcher ---

    def test_unsupported_doc_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            self._build([{"type": "NarrativeText", "text": "hello", "metadata": {}}], "xlsx")

    def test_empty_element_list_returns_empty_result(self) -> None:
        result = self._build([], "pdf")
        self.assertEqual(result.chunks, [])
        self.assertEqual(result.skipped_messages, [])


if __name__ == "__main__":
    unittest.main()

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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking._shared.chunk_by_title",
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking._shared.chunk_by_title",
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", side_effect=fake_chunk_by_title):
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking._shared.chunk_by_title",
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking._shared.chunk_by_title",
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch(
                "document_ingestion.chunking._shared.chunk_by_title",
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", side_effect=fake_chunk_by_title):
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

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=_fake_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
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


    # ------------------------------------------------------------------ DOCX --

    def test_docx_page_break_is_excluded_from_text_elements(self) -> None:
        element_dicts = [
            {"type": "NarrativeText", "text": "Before break.", "metadata": {"page_number": 1}},
            {"type": "PageBreak", "text": "", "metadata": {"page_number": 1}},
            {"type": "NarrativeText", "text": "After break.", "metadata": {"page_number": 2}},
        ]
        received: list[Any] = []

        def capture_dict_to_elements(dicts: list[dict[str, Any]]) -> list[FakeElement]:
            received.extend(dicts)
            return _fake_dict_to_elements(dicts)

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=capture_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
                build_document_chunks(
                    element_dicts,
                    doc_type="docx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        passed_types = [d.get("type") for d in received]
        self.assertNotIn("PageBreak", passed_types)
        self.assertIn("NarrativeText", passed_types)
        self.assertEqual(len(received), 2)

    def test_docx_table_passes_through_as_text(self) -> None:
        element_dicts = [
            {"type": "NarrativeText", "text": "Intro.", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Col A Col B", "metadata": {"page_number": 1}},
        ]
        received: list[Any] = []

        def capture_dict_to_elements(dicts: list[dict[str, Any]]) -> list[FakeElement]:
            received.extend(dicts)
            return _fake_dict_to_elements(dicts)

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=capture_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
                build_document_chunks(
                    element_dicts,
                    doc_type="docx",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        # DOCX tables are NOT separated — they pass to chunk_by_title as plain text
        passed_types = [d.get("type") for d in received]
        self.assertIn("Table", passed_types)

    # ------------------------------------------------------------------ PDF ---

    def test_pdf_table_and_image_excluded_from_text_chunks(self) -> None:
        element_dicts = [
            {"type": "NarrativeText", "text": "Intro.", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Col A Col B", "metadata": {"page_number": 1}},
            {"type": "Image", "text": "diagram", "metadata": {"page_number": 1}},
        ]
        received: list[Any] = []

        def capture_dict_to_elements(dicts: list[dict[str, Any]]) -> list[FakeElement]:
            received.extend(dicts)
            return _fake_dict_to_elements(dicts)

        with patch("document_ingestion.chunking._shared.dict_to_elements", side_effect=capture_dict_to_elements):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
                build_document_chunks(
                    element_dicts,
                    doc_type="pdf",
                    max_characters=1200,
                    new_after_n_chars=1000,
                    overlap=150,
                    overlap_all=False,
                    multipage_sections=True,
                    combine_text_under_n_chars=0,
                )

        # Only NarrativeText should reach chunk_by_title; Table/Image are handled separately
        passed_types = [d.get("type") for d in received]
        self.assertNotIn("Table", passed_types)
        self.assertNotIn("Image", passed_types)
        self.assertIn("NarrativeText", passed_types)

    def test_pdf_table_with_no_text_no_html_is_skipped(self) -> None:
        element_dicts = [
            {"type": "Table", "text": "", "metadata": {"page_number": 2}},
        ]

        with patch("document_ingestion.chunking._shared.dict_to_elements", return_value=[]):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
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
            ["Skipped table chunk at page-0002 | table-0001: no searchable text"],
        )

    def test_pdf_multiple_tables_on_same_page_get_distinct_ordinals(self) -> None:
        element_dicts = [
            {"type": "Table", "text": "First table", "metadata": {"page_number": 1}},
            {"type": "Table", "text": "Second table", "metadata": {"page_number": 1}},
        ]

        with patch("document_ingestion.chunking._shared.dict_to_elements", return_value=[]):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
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

        table_locations = [c.location for c in result.chunks if c.chunk_type == "table"]
        self.assertEqual(table_locations, ["page-0001 | table-0001", "page-0001 | table-0002"])

    # ------------------------------------------------------------------ PPTX --

    def test_pptx_table_chunk_carries_slide_metadata(self) -> None:
        element_dicts = [
            {"type": "Title", "text": "Budget Overview", "metadata": {"page_number": 3}},
            {"type": "Table", "text": "Dept Cost", "metadata": {"page_number": 3}},
        ]

        with patch("document_ingestion.chunking._shared.dict_to_elements", return_value=[]):
            with patch("document_ingestion.chunking._shared.chunk_by_title", return_value=[]):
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

        table_chunks = [c for c in result.chunks if c.chunk_type == "table"]
        self.assertEqual(len(table_chunks), 1)
        self.assertEqual(table_chunks[0].location, "slide-0003 | table-0001")
        self.assertEqual(table_chunks[0].metadata["slide_number"], 3)
        self.assertEqual(table_chunks[0].metadata["slide_title"], "Budget Overview")

    # ----------------------------------------------------------- dispatcher ---

    def test_unsupported_doc_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_document_chunks(
                [{"type": "NarrativeText", "text": "hello", "metadata": {}}],
                doc_type="xlsx",
                max_characters=1200,
                new_after_n_chars=1000,
                overlap=150,
                overlap_all=False,
                multipage_sections=True,
                combine_text_under_n_chars=0,
            )

    def test_empty_element_list_returns_empty_result(self) -> None:
        result = build_document_chunks(
            [],
            doc_type="pdf",
            max_characters=1200,
            new_after_n_chars=1000,
            overlap=150,
            overlap_all=False,
            multipage_sections=True,
            combine_text_under_n_chars=0,
        )
        self.assertEqual(result.chunks, [])
        self.assertEqual(result.skipped_messages, [])


if __name__ == "__main__":
    unittest.main()
