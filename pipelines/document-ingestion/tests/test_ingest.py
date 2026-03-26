from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from document_ingestion.ingest import _collect_documents, _document_config
from document_ingestion.settings import Settings


class CollectDocumentsTests(unittest.TestCase):
    def test_collect_documents_includes_supported_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.docx").write_text("x", encoding="utf-8")
            (root / "b.pdf").write_text("x", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "c.pptx").write_text("x", encoding="utf-8")
            (root / "d.txt").write_text("x", encoding="utf-8")

            documents = _collect_documents(root, "*")

            self.assertEqual(
                documents,
                [
                    root / "a.docx",
                    root / "b.pdf",
                    root / "nested" / "c.pptx",
                ],
            )

    def test_collect_documents_respects_glob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "alpha.docx").write_text("x", encoding="utf-8")
            (root / "beta.pdf").write_text("x", encoding="utf-8")
            (root / "gamma.pptx").write_text("x", encoding="utf-8")

            documents = _collect_documents(root, "*.pdf")

            self.assertEqual(documents, [root / "beta.pdf"])

    def test_document_config_sets_pptx_options(self) -> None:
        settings = Settings(
            qdrant_url="https://example.com",
            qdrant_api_key="qdrant-key",
            cohere_api_key="cohere-key",
        )

        config = _document_config(Path("deck.pptx"), settings)

        self.assertEqual(config["strategy"], "hi_res")
        self.assertEqual(config["extra_fields"], (("include_slide_notes", "false"),))


if __name__ == "__main__":
    unittest.main()
