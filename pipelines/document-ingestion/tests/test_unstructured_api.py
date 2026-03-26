from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from document_ingestion.settings import Settings
from document_ingestion.unstructured_api import PDF_MIME_TYPE, UnstructuredClient


class UnstructuredClientTests(unittest.TestCase):
    def test_partition_file_sends_strategy_and_extract_image_block_types(self) -> None:
        settings = Settings(
            qdrant_url="https://example.com",
            qdrant_api_key="qdrant-key",
            cohere_api_key="cohere-key",
        )
        client = UnstructuredClient(settings)

        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "sample.pdf"
            file_path.write_bytes(b"%PDF-1.7\n")

            with patch("document_ingestion.unstructured_api.httpx.post", return_value=response) as mock_post:
                client.partition_file(
                    file_path,
                    mime_type=PDF_MIME_TYPE,
                    strategy="hi_res",
                    extract_image_block_types=["Image", "Table"],
                )

        call = mock_post.call_args
        self.assertIsNotNone(call)
        self.assertEqual(
            call.kwargs["data"],
            {
                "content_type": PDF_MIME_TYPE,
                "strategy": "hi_res",
                "extract_image_block_types": ["Image", "Table"],
            },
        )

        request = httpx.Request(
            "POST",
            "http://example.com",
            data=call.kwargs["data"],
            files={"files": ("sample.pdf", b"%PDF-1.7\n", PDF_MIME_TYPE)},
        )
        self.assertGreater(len(request.read()), 0)


if __name__ == "__main__":
    unittest.main()
