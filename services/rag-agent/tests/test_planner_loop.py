from __future__ import annotations

import unittest

from diig_rag_agent.graph import RagWorkflow
from diig_rag_agent.schemas import RetrievedChunk


def _chunk(chunk_id: str, title: str, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        score=score,
        document_id=f"doc-{chunk_id}",
        source_url=f"https://example.com/{chunk_id}",
        title=title,
        chunk_location=f"chunk-{chunk_id}",
        acl={},
        text=text,
        metadata={
            "page_number": 1,
            "retrieval": {
                "matched_retrievers": ["dense"],
                "dense_rank": 1,
                "dense_score": score,
                "lexical_rank": None,
                "lexical_score": None,
            },
        },
    )


class _LoopingLLMClient:
    def __init__(self, plan_steps: list[tuple[dict[str, object], dict[str, int], dict[str, object]]]) -> None:
        self._plan_steps = list(plan_steps)
        self.plan_calls = 0
        self.seen_planner_messages: list[list[dict[str, object]]] = []

    def plan_tool_step(self, **kwargs):
        self.seen_planner_messages.append(list(kwargs.get("planner_messages", [])))
        step = self._plan_steps[self.plan_calls]
        self.plan_calls += 1
        return step

    def generate_answer(self, **kwargs):
        return "Combined answer [1] [2].", {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


class _QueryRetriever:
    def __init__(self, results_by_query: dict[str, list[RetrievedChunk]]) -> None:
        self._results_by_query = dict(results_by_query)

    def retrieve_chunks(
        self,
        query: str,
        filters: dict[str, object],
        top_k: int,
        **kwargs: object,
    ) -> list[RetrievedChunk]:
        return list(self._results_by_query.get(query, []))


class RagPlannerLoopTests(unittest.TestCase):
    def test_workflow_loops_planner_and_dedupes_chunks_across_rounds(self) -> None:
        llm_client = _LoopingLLMClient(
            [
                (
                    {
                        "should_continue": True,
                        "pending_tool_call": {
                            "id": "call-1",
                            "name": "retrieve_chunks",
                            "arguments": {"query": "first search", "top_k": 4, "k_dense": 2, "k_lexical": 2},
                        },
                    },
                    {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "retrieve_chunks",
                                    "arguments": '{"query":"first search","top_k":4,"k_dense":2,"k_lexical":2}',
                                },
                            }
                        ],
                    },
                ),
                (
                    {
                        "should_continue": True,
                        "pending_tool_call": {
                            "id": "call-2",
                            "name": "retrieve_chunks",
                            "arguments": {"query": "second search", "top_k": 4, "k_dense": 1, "k_lexical": 4},
                        },
                    },
                    {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-2",
                                "type": "function",
                                "function": {
                                    "name": "retrieve_chunks",
                                    "arguments": '{"query":"second search","top_k":4,"k_dense":1,"k_lexical":4}',
                                },
                            }
                        ],
                    },
                ),
                (
                    {
                        "should_continue": False,
                        "pending_tool_call": None,
                    },
                    {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
                    {"role": "assistant", "content": "ENOUGH_CONTEXT"},
                ),
            ]
        )
        retriever = _QueryRetriever(
            {
                "first search": [_chunk("1", "First", "first result", 0.91)],
                "second search": [
                    _chunk("1", "First", "first result duplicate", 0.88),
                    _chunk("2", "Second", "second result", 0.86),
                ],
            }
        )
        workflow = RagWorkflow(llm_client=llm_client, retriever=retriever, max_tool_rounds=4)

        state = workflow.run(
            messages=[{"role": "user", "content": "Tell me about the policy"}],
            user_query="Tell me about the policy",
            filters={},
            top_k=6,
            temperature=None,
            max_tokens=None,
            top_p=None,
        )

        self.assertEqual(3, llm_client.plan_calls)
        self.assertEqual(2, len(state["retrieved_chunks"]))
        self.assertEqual(2, state["retrieval_round_count"])
        self.assertEqual(2, state["tool_round_count"])
        self.assertEqual(2, len(state["tool_trace"]))
        self.assertEqual("retrieve_chunks", state["tool_trace"][0]["name"])
        self.assertEqual("first search", state["tool_trace"][0]["arguments"]["query"])
        self.assertEqual(37, state["planner_usage"]["total_tokens"])
        self.assertIn("Source [1]", state["formatted_context"])
        self.assertIn("Source [2]", state["formatted_context"])
        self.assertEqual("Combined answer [1] [2].", state["answer_text"])

        self.assertEqual([], llm_client.seen_planner_messages[0])
        second_call_messages = llm_client.seen_planner_messages[1]
        self.assertEqual("assistant", second_call_messages[0]["role"])
        self.assertEqual("tool", second_call_messages[1]["role"])
        self.assertIn("first result", str(second_call_messages[1]["content"]))

    def test_workflow_stops_after_max_tool_rounds(self) -> None:
        repeating_plan_step = (
            {
                "should_continue": True,
                "pending_tool_call": {
                    "id": "call-repeat",
                    "name": "retrieve_chunks",
                    "arguments": {"query": "repeat", "top_k": 3, "k_dense": 1, "k_lexical": 1},
                },
            },
            {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-repeat",
                        "type": "function",
                        "function": {
                            "name": "retrieve_chunks",
                            "arguments": '{"query":"repeat","top_k":3,"k_dense":1,"k_lexical":1}',
                        },
                    }
                ],
            },
        )
        llm_client = _LoopingLLMClient([repeating_plan_step, repeating_plan_step, repeating_plan_step])
        retriever = _QueryRetriever({"repeat": [_chunk("1", "Only", "repeat result", 0.8)]})
        workflow = RagWorkflow(llm_client=llm_client, retriever=retriever, max_tool_rounds=2)

        state = workflow.run(
            messages=[{"role": "user", "content": "repeat"}],
            user_query="repeat",
            filters={},
            top_k=6,
            temperature=None,
            max_tokens=None,
            top_p=None,
        )

        self.assertEqual(2, llm_client.plan_calls)
        self.assertEqual(2, state["tool_round_count"])
        self.assertEqual(2, len(state["tool_trace"]))
        self.assertEqual(1, len(state["retrieved_chunks"]))
        self.assertIn("Source [1]", state["formatted_context"])


if __name__ == "__main__":
    unittest.main()
