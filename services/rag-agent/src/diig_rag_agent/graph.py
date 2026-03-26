from __future__ import annotations

import json
import logging
from collections import OrderedDict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .generation import LiteLLMChatClient
from .retrieval import Retriever
from .schemas import CitationSource, RetrievedChunk

logger = logging.getLogger("uvicorn.error")


class RagGraphState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    user_query: str
    requested_filters: dict[str, Any]
    requested_top_k: int
    temperature: float | None
    max_tokens: int | None
    top_p: float | None
    retrieval_plan: dict[str, Any]
    retrieved_chunks: list[dict[str, Any]]
    formatted_context: str
    citation_sources: list[dict[str, Any]]
    answer_text: str
    planner_usage: dict[str, int]
    answer_usage: dict[str, int]


class RagWorkflow:
    def __init__(self, llm_client: LiteLLMChatClient, retriever: Retriever) -> None:
        self._llm_client = llm_client
        self._retriever = retriever

        graph = StateGraph(RagGraphState)
        graph.add_node("plan_retrieval", self._plan_retrieval)
        graph.add_node("retrieve_chunks", self._retrieve_chunks)
        graph.add_node("format_context", self._format_context)
        graph.add_node("generate_answer", self._generate_answer)

        graph.add_edge(START, "plan_retrieval")
        graph.add_conditional_edges(
            "plan_retrieval",
            self._route_after_plan,
            {
                "retrieve": "retrieve_chunks",
                "answer": "generate_answer",
            },
        )
        graph.add_edge("retrieve_chunks", "format_context")
        graph.add_edge("format_context", "generate_answer")
        graph.add_edge("generate_answer", END)

        self._graph = graph.compile()

    def run(
        self,
        *,
        messages: list[dict[str, Any]],
        user_query: str,
        filters: dict[str, Any],
        top_k: int,
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
    ) -> dict[str, Any]:
        initial_state: RagGraphState = {
            "messages": messages,
            "user_query": user_query,
            "requested_filters": filters,
            "requested_top_k": top_k,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "formatted_context": "No retrieval context was used.",
            "citation_sources": [],
            "retrieved_chunks": [],
            "answer_text": "",
            "planner_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "answer_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        return self._graph.invoke(initial_state)

    def _plan_retrieval(self, state: RagGraphState) -> dict[str, Any]:
        plan, usage = self._llm_client.plan_retrieval(
            messages=state["messages"],
            default_filters=state["requested_filters"],
            default_top_k=state["requested_top_k"],
            latest_user_query=state["user_query"],
        )
        return {"retrieval_plan": plan, "planner_usage": usage}

    def _route_after_plan(self, state: RagGraphState) -> str:
        plan = state.get("retrieval_plan") or {}
        return "retrieve" if plan.get("should_retrieve") else "answer"

    def _retrieve_chunks(self, state: RagGraphState) -> dict[str, Any]:
        plan = state.get("retrieval_plan") or {}
        query = str(plan.get("query") or state["user_query"])
        filters = plan.get("filters") if isinstance(plan.get("filters"), dict) else {}
        top_k = int(plan.get("top_k") or state["requested_top_k"])
        logger.info(
            "RAG tool call: %s",
            json.dumps(
                {
                    "tool": "retrieve_chunks",
                    "params": {
                        "query": query,
                        "filters": filters,
                        "top_k": top_k,
                    },
                },
                ensure_ascii=False,
            ),
        )
        chunks = self._retriever.retrieve_chunks(
            query,
            filters,
            top_k,
        )
        return {"retrieved_chunks": [chunk.model_dump() for chunk in chunks]}

    def _format_context(self, state: RagGraphState) -> dict[str, Any]:
        chunks = [RetrievedChunk.model_validate(chunk) for chunk in state.get("retrieved_chunks", [])]
        if not chunks:
            formatted_context = "No relevant chunks were retrieved."
            logger.info("RAG context returned:\n%s", formatted_context)
            return {"formatted_context": formatted_context, "citation_sources": []}

        grouped_sources: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for chunk in chunks:
            key = chunk.document_id or chunk.source_url or chunk.title
            if key not in grouped_sources:
                grouped_sources[key] = {
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "source_url": chunk.source_url,
                    "acl": chunk.acl,
                    "excerpts": [],
                }
            grouped_sources[key]["excerpts"].append(
                {
                    "location": chunk.chunk_location or "unknown",
                    "text": chunk.text,
                }
            )

        context_parts: list[str] = []
        citation_sources: list[dict[str, Any]] = []
        for citation_id, source in enumerate(grouped_sources.values(), start=1):
            excerpts = source["excerpts"]
            citation_sources.append(
                CitationSource(
                    citation_id=citation_id,
                    document_id=source["document_id"],
                    title=source["title"],
                    source_url=source["source_url"],
                    acl=source["acl"] if isinstance(source["acl"], dict) else {},
                    locations=[excerpt["location"] for excerpt in excerpts],
                ).model_dump()
            )

            excerpt_lines = []
            for excerpt in excerpts:
                excerpt_lines.append(
                    f"- location: {excerpt['location']}\n  excerpt: {excerpt['text']}"
                )

            source_url = source["source_url"] or "n/a"
            context_parts.append(
                "\n".join(
                    [
                        f"Source [{citation_id}]",
                        f"document_id: {source['document_id']}",
                        f"title: {source['title']}",
                        f"source_url: {source_url}",
                        f"acl: {source['acl'] if source['acl'] else {}}",
                        "excerpts:",
                        *excerpt_lines,
                    ]
                )
            )

        formatted_context = "\n\n".join(context_parts)
        logger.info("RAG context returned:\n%s", formatted_context)
        return {
            "formatted_context": formatted_context,
            "citation_sources": citation_sources,
        }

    def _generate_answer(self, state: RagGraphState) -> dict[str, Any]:
        answer_text, usage = self._llm_client.generate_answer(
            messages=state["messages"],
            formatted_context=state.get("formatted_context", "No relevant chunks were retrieved."),
            temperature=state.get("temperature"),
            max_tokens=state.get("max_tokens"),
            top_p=state.get("top_p"),
        )
        sources = [CitationSource.model_validate(source) for source in state.get("citation_sources", [])]
        return {
            "answer_text": _append_sources(answer_text, sources),
            "answer_usage": usage,
        }


def _append_sources(answer_text: str, sources: list[CitationSource]) -> str:
    if not sources:
        return answer_text

    lines = ["Sources:"]
    for source in sources:
        source_url = source.source_url or "n/a"
        lines.append(
            f"[{source.citation_id}] {source.title} | document_id={source.document_id} | {source_url}"
        )

    answer = answer_text.rstrip()
    return f"{answer}\n\n" + "\n".join(lines)
