from __future__ import annotations

import unittest
from types import SimpleNamespace

from diig_rag_agent.generation import LiteLLMChatClient
from diig_rag_agent.retrieval import ReciprocalRankFusionStrategy
from diig_rag_agent.schemas import RetrievedChunk


class RetrievalFusionTests(unittest.TestCase):
    def test_rrf_fuses_dense_and_lexical_ranks(self) -> None:
        strategy = ReciprocalRankFusionStrategy()
        dense_chunks = [
            RetrievedChunk(
                id="chunk-a",
                score=0.91,
                document_id="doc-a",
                source_url=None,
                title="A",
                chunk_location="chunk-1",
                acl={},
                text="alpha",
                metadata={},
            ),
            RetrievedChunk(
                id="chunk-b",
                score=0.84,
                document_id="doc-b",
                source_url=None,
                title="B",
                chunk_location="chunk-2",
                acl={},
                text="bravo",
                metadata={},
            ),
        ]
        lexical_chunks = [
            RetrievedChunk(
                id="chunk-b",
                score=3.2,
                document_id="doc-b",
                source_url=None,
                title="B",
                chunk_location="chunk-2",
                acl={},
                text="bravo",
                metadata={},
            ),
            RetrievedChunk(
                id="chunk-c",
                score=2.7,
                document_id="doc-c",
                source_url=None,
                title="C",
                chunk_location="chunk-3",
                acl={},
                text="charlie",
                metadata={},
            ),
        ]

        fused = strategy.fuse(
            dense_chunks=dense_chunks,
            lexical_chunks=lexical_chunks,
            top_k=3,
        )

        self.assertEqual(["chunk-b", "chunk-a", "chunk-c"], [chunk.id for chunk in fused])
        self.assertAlmostEqual((1 / 62) + (1 / 61), fused[0].score or 0.0)
        self.assertEqual(
            ["dense", "lexical"],
            fused[0].metadata["retrieval"]["matched_retrievers"],
        )
        self.assertEqual(2, fused[0].metadata["retrieval"]["dense_rank"])
        self.assertEqual(1, fused[0].metadata["retrieval"]["lexical_rank"])


class RetrievalPlannerTests(unittest.TestCase):
    def test_plan_retrieval_parses_dense_and_lexical_counts(self) -> None:
        client = LiteLLMChatClient.__new__(LiteLLMChatClient)
        client._settings = SimpleNamespace(
            generation_model="test-model",
            planner_temperature=0.0,
        )
        client._chat_completion = lambda payload: {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "retrieve_chunks",
                                    "arguments": (
                                        '{"query":"Jane Doe resume","top_k":4,"k_dense":2,"k_lexical":6}'
                                    )
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {},
        }

        plan, usage = client.plan_retrieval(
            messages=[{"role": "user", "content": "Find Jane Doe's resume"}],
            default_filters={},
            default_top_k=6,
            latest_user_query="Find Jane Doe's resume",
        )

        self.assertTrue(plan["should_retrieve"])
        self.assertEqual("Jane Doe resume", plan["query"])
        self.assertEqual(4, plan["top_k"])
        self.assertEqual(2, plan["k_dense"])
        self.assertEqual(6, plan["k_lexical"])
        self.assertEqual(0, usage["total_tokens"])

    def test_plan_retrieval_keeps_at_least_one_candidate_source(self) -> None:
        client = LiteLLMChatClient.__new__(LiteLLMChatClient)
        client._settings = SimpleNamespace(
            generation_model="test-model",
            planner_temperature=0.0,
        )
        client._chat_completion = lambda payload: {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "retrieve_chunks",
                                    "arguments": (
                                        '{"query":"specific keyword","top_k":5,"k_dense":0,"k_lexical":0}'
                                    )
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {},
        }

        plan, _ = client.plan_retrieval(
            messages=[{"role": "user", "content": "specific keyword"}],
            default_filters={},
            default_top_k=6,
            latest_user_query="specific keyword",
        )

        self.assertEqual(5, plan["top_k"])
        self.assertEqual(5, plan["k_dense"])
        self.assertEqual(0, plan["k_lexical"])


if __name__ == "__main__":
    unittest.main()
