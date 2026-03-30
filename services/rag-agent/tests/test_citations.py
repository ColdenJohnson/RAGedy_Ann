from __future__ import annotations

import unittest

from diig_rag_agent.graph import RagWorkflow, _remap_citations_to_used_chunks
from diig_rag_agent.main import _build_openwebui_sources, _prepend_tool_calls_to_answer
from diig_rag_agent.schemas import RetrievedChunk


class _FakeLLMClient:
    def plan_tool_step(self, **kwargs):  # pragma: no cover - not used in these tests
        raise NotImplementedError

    def generate_answer(self, **kwargs):  # pragma: no cover - not used in these tests
        raise NotImplementedError


class _FakeRetriever:
    def retrieve_chunks(
        self, query: str, filters: dict[str, object], top_k: int, **kwargs: object
    ) -> list[RetrievedChunk]:  # pragma: no cover - not used in these tests
        raise NotImplementedError


class RagCitationTests(unittest.TestCase):
    def test_format_context_keeps_chunk_level_citations(self) -> None:
        workflow = RagWorkflow(
            llm_client=_FakeLLMClient(),
            retriever=_FakeRetriever(),
        )
        chunks = [
            RetrievedChunk(
                id="chunk-1",
                score=0.92,
                document_id="policy-001",
                source_url="https://example.com/policy",
                title="Analyst Policy",
                chunk_location="pages=1",
                acl={},
                text="Analysts must attend the weekly meeting.",
                metadata={"page_number": 1, "chunk_index": 1},
            ),
            RetrievedChunk(
                id="chunk-2",
                score=0.88,
                document_id="policy-001",
                source_url="https://example.com/policy",
                title="Analyst Policy",
                chunk_location="pages=2",
                acl={},
                text="Managers approve remote exceptions.",
                metadata={"page_number": 2, "chunk_index": 2},
            ),
        ]

        result = workflow._format_context({"retrieved_chunks": [chunk.model_dump() for chunk in chunks]})

        self.assertIn("Source [1]", result["formatted_context"])
        self.assertIn("Source [2]", result["formatted_context"])
        self.assertIn("chunk_id: chunk-1", result["formatted_context"])
        self.assertIn("chunk_id: chunk-2", result["formatted_context"])
        self.assertEqual(2, len(result["citation_sources"]))
        self.assertEqual("chunk-1", result["citation_sources"][0]["chunk_id"])
        self.assertEqual("chunk-2", result["citation_sources"][1]["chunk_id"])

    def test_build_openwebui_sources_preserves_exact_chunk_metadata(self) -> None:
        sources = _build_openwebui_sources(
            [
                {
                    "citation_id": 1,
                    "chunk_id": "chunk-1",
                    "document_id": "policy-001",
                    "title": "Analyst Policy",
                    "source_url": "https://example.com/policy",
                    "chunk_location": "pages=3",
                    "acl": {},
                    "text": "Managers approve remote exceptions.",
                    "metadata": {
                        "page_number": 3,
                        "file_name": "policy.pdf",
                        "file_path": "hr/policy.pdf",
                        "chunk_index": 7,
                    },
                    "score": 0.88,
                }
            ]
        )

        self.assertEqual(1, len(sources))
        source = sources[0]
        self.assertEqual("chunk-1", source["source"]["id"])
        self.assertEqual("https://example.com/policy", source["source"]["url"])
        self.assertEqual(["Managers approve remote exceptions."], source["document"])
        self.assertEqual(1, source["metadata"][0]["citation_id"])
        self.assertEqual("chunk-1", source["metadata"][0]["source"])
        self.assertEqual("chunk-1", source["metadata"][0]["chunk_id"])
        self.assertEqual("policy-001", source["metadata"][0]["document_id"])
        self.assertEqual("https://example.com/policy", source["metadata"][0]["source_url"])
        self.assertEqual(0.88, source["metadata"][0]["score"])
        self.assertEqual(2, source["metadata"][0]["page"])
        self.assertEqual("policy.pdf", source["metadata"][0]["file_name"])
        self.assertEqual("chunk-1", source["metadata"][0]["debug"]["chunk_id"])
        self.assertEqual(0.88, source["metadata"][0]["debug"]["score"])
        self.assertEqual(7, source["metadata"][0]["debug"]["chunk_metadata"]["chunk_index"])

    def test_remap_citations_filters_unused_chunks(self) -> None:
        answer_text, sources = _remap_citations_to_used_chunks(
            "Policy says 20 PTO days [3].",
            [
                {
                    "citation_id": 1,
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "title": "Chunk 1",
                    "source_url": None,
                    "chunk_location": "page 1",
                    "acl": {},
                    "text": "one",
                    "metadata": {},
                    "score": None,
                },
                {
                    "citation_id": 2,
                    "chunk_id": "chunk-2",
                    "document_id": "doc-2",
                    "title": "Chunk 2",
                    "source_url": None,
                    "chunk_location": "page 2",
                    "acl": {},
                    "text": "two",
                    "metadata": {},
                    "score": None,
                },
                {
                    "citation_id": 3,
                    "chunk_id": "chunk-3",
                    "document_id": "doc-3",
                    "title": "Chunk 3",
                    "source_url": None,
                    "chunk_location": "page 3",
                    "acl": {},
                    "text": "three",
                    "metadata": {},
                    "score": None,
                },
            ],
        )

        self.assertEqual("Policy says 20 PTO days [1].", answer_text)
        self.assertEqual(1, len(sources))
        self.assertEqual("chunk-3", sources[0]["chunk_id"])
        self.assertEqual(1, sources[0]["citation_id"])

    def test_prepend_tool_calls_to_answer_uses_openwebui_details_blocks(self) -> None:
        content = _prepend_tool_calls_to_answer(
            "Final answer [1].",
            [
                {
                    "call_id": "call-1",
                    "name": "retrieve_chunks",
                    "arguments": {"query": "analyst policy", "top_k": 4},
                    "result": {
                        "tool": "retrieve_chunks",
                        "signals": {"returned_chunk_count": 2},
                    },
                }
            ],
        )

        self.assertIn('<details type="tool_calls" done="true"', content)
        self.assertIn('name="retrieve_chunks"', content)
        self.assertIn("Final answer [1].", content)


if __name__ == "__main__":
    unittest.main()
