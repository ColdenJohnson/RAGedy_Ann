from __future__ import annotations

import unittest

from diig_rag_agent.graph import RagWorkflow
from diig_rag_agent.schemas import RetrievedChunk


class _FakeLLMClient:
    def plan_tool_step(self, **kwargs):  # pragma: no cover - not used in these tests
        raise NotImplementedError

    def generate_answer(self, **kwargs):  # pragma: no cover - not used in these tests
        raise NotImplementedError


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve_chunks(
        self,
        query: str,
        filters: dict[str, object],
        top_k: int,
        **kwargs: object,
    ) -> list[RetrievedChunk]:
        return list(self._chunks)


class RagGraphLoggingTests(unittest.TestCase):
    def test_execute_tool_logs_readable_retrieval_round_summary(self) -> None:
        workflow = RagWorkflow(
            llm_client=_FakeLLMClient(),
            retriever=_FakeRetriever([]),
        )

        with self.assertLogs("uvicorn.error", level="INFO") as captured:
            workflow._execute_tool(
                {
                    "user_query": "what is the analyst policy?",
                    "requested_filters": {},
                    "requested_top_k": 6,
                    "planner_messages": [],
                    "pending_tool_call": {
                        "id": "call-1",
                        "name": "retrieve_chunks",
                        "arguments": {
                            "query": "analyst policy",
                            "filters": {"doc_type": "pdf"},
                            "top_k": 4,
                            "k_dense": 2,
                            "k_lexical": 5,
                        },
                    },
                }
            )

        self.assertEqual(len(captured.output), 1)
        self.assertIn("RAG retrieval round:", captured.output[0])
        self.assertIn("Planner retrieval 1", captured.output[0])
        self.assertIn("query: analyst policy", captured.output[0])
        self.assertIn("settings: top_k=4, dense=2, lexical=5", captured.output[0])
        self.assertIn('filters: {"doc_type": "pdf"}', captured.output[0])
        self.assertIn("results: 0 chunk(s), 0 document(s)", captured.output[0])

    def test_format_context_logs_the_context_seen_by_the_model(self) -> None:
        workflow = RagWorkflow(
            llm_client=_FakeLLMClient(),
            retriever=_FakeRetriever([]),
        )
        chunk = RetrievedChunk(
            id="chunk-1",
            score=0.92,
            document_id="policy-001",
            source_url="https://example.com/policy",
            title="Analyst Policy",
            chunk_location="chunk-0001 | pages=1",
            acl={},
            text="Analysts must attend the weekly meeting.",
            metadata={},
        )

        with self.assertLogs("uvicorn.error", level="INFO") as captured:
            result = workflow._format_context(
                {
                    "retrieved_chunks": [chunk.model_dump()],
                }
            )

        self.assertIn("Source [1]", result["formatted_context"])
        self.assertIn("Analysts must attend the weekly meeting.", result["formatted_context"])
        self.assertEqual(len(captured.output), 1)
        self.assertIn("RAG context returned:", captured.output[0])
        self.assertIn("Source [1]", captured.output[0])
        self.assertIn("Analysts must attend the weekly meeting.", captured.output[0])


if __name__ == "__main__":
    unittest.main()
