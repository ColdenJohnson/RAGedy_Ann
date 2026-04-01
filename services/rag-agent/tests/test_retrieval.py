from __future__ import annotations

import unittest

from langchain_core.messages import AIMessage, HumanMessage

from diig_rag_agent.generation import LiteLLMChatClient, PLANNER_SYSTEM_PROMPT
from diig_rag_agent.retrieval import ReciprocalRankFusionStrategy
from diig_rag_agent.schemas import RetrievedChunk
from diig_rag_agent.tools import build_rag_tools


class _FakePlannerModel:
    def __init__(self, response: AIMessage) -> None:
        self._response = response
        self.bound_tools = None
        self.bound_kwargs: dict[str, object] = {}
        self.invocations: list[list[object]] = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        self.bound_kwargs = dict(kwargs)
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        return self._response


class _FakeAnswerModel:
    def __init__(self, response: AIMessage) -> None:
        self._response = response
        self.bound_kwargs: dict[str, object] = {}
        self.invocations: list[list[object]] = []

    def bind(self, **kwargs):
        self.bound_kwargs = dict(kwargs)
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        return self._response


class _FakeRetriever:
    def retrieve_chunks(self, *args, **kwargs):
        return []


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
    def test_plan_tool_step_returns_native_tool_calls_and_usage(self) -> None:
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "retrieve_chunks",
                    "args": {
                        "query": "Jane Doe resume",
                        "top_k": 4,
                        "k_dense": 2,
                        "k_lexical": 6,
                    },
                    "type": "tool_call",
                }
            ],
            usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        )
        client = LiteLLMChatClient.__new__(LiteLLMChatClient)
        client._planner_llm = _FakePlannerModel(response)

        tools = build_rag_tools(_FakeRetriever())
        message, usage = client.plan_tool_step(
            messages=[HumanMessage(content="Find Jane Doe's resume")],
            tools=tools,
        )

        self.assertEqual("Jane Doe resume", message.tool_calls[0]["args"]["query"])
        self.assertEqual(5, usage["total_tokens"])
        self.assertTrue(client._planner_llm.bound_kwargs["parallel_tool_calls"])
        self.assertEqual("retrieve_chunks", client._planner_llm.bound_tools[0].name)
        self.assertEqual(PLANNER_SYSTEM_PROMPT, client._planner_llm.invocations[0][0].content)

    def test_generate_answer_uses_answer_model_and_overrides(self) -> None:
        response = AIMessage(
            content="Answer [1]",
            usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
        )
        client = LiteLLMChatClient.__new__(LiteLLMChatClient)
        client._answer_llm = _FakeAnswerModel(response)

        answer, usage = client.generate_answer(
            messages=[HumanMessage(content="What does the policy say?")],
            formatted_context="Source [1]\nTitle: Policy\nContent: Example policy text.",
            temperature=0.5,
            max_tokens=256,
            top_p=0.9,
        )

        self.assertEqual("Answer [1]", answer)
        self.assertEqual(6, usage["total_tokens"])
        self.assertEqual(
            {"temperature": 0.5, "max_tokens": 256, "top_p": 0.9},
            client._answer_llm.bound_kwargs,
        )
        self.assertIn("Retrieved context:", client._answer_llm.invocations[0][0].content)


if __name__ == "__main__":
    unittest.main()
