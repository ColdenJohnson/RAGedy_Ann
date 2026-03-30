from __future__ import annotations

import json
import logging
import re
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
        k_dense = _candidate_top_k(plan.get("k_dense"), default=top_k)
        k_lexical = _candidate_top_k(plan.get("k_lexical"), default=top_k)
        if k_dense <= 0 and k_lexical <= 0:
            k_dense = top_k
        logger.info(
            "RAG tool call: %s",
            json.dumps(
                {
                    "tool": "retrieve_chunks",
                    "params": {
                        "query": query,
                        "filters": filters,
                        "top_k": top_k,
                        "k_dense": k_dense,
                        "k_lexical": k_lexical,
                    },
                },
                ensure_ascii=False,
            ), 
        )
        chunks = self._retriever.retrieve_chunks(
            query,
            filters,
            top_k,
            k_dense=k_dense,
            k_lexical=k_lexical,
        )
        return {"retrieved_chunks": [chunk.model_dump() for chunk in chunks]}

    def _format_context(self, state: RagGraphState) -> dict[str, Any]:
        chunks = [RetrievedChunk.model_validate(chunk) for chunk in state.get("retrieved_chunks", [])]
        if not chunks:
            formatted_context = "No relevant chunks were retrieved."
            logger.info("RAG context returned:\n%s", formatted_context)
            return {"formatted_context": formatted_context, "citation_sources": []}

        context_parts: list[str] = []
        citation_sources: list[dict[str, Any]] = []
        for citation_id, chunk in enumerate(chunks, start=1):
            citation_sources.append(
                CitationSource(
                    citation_id=citation_id,
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    title=chunk.title,
                    source_url=chunk.source_url,
                    chunk_location=chunk.chunk_location,
                    acl=chunk.acl if isinstance(chunk.acl, dict) else {},
                    text=chunk.text,
                    metadata=chunk.metadata if isinstance(chunk.metadata, dict) else {},
                    score=chunk.score,
                ).model_dump()
            )

            source_url = chunk.source_url or "n/a"
            metadata_summary = _summarize_metadata_for_prompt(chunk.metadata)
            score_text = f"{chunk.score:.4f}" if isinstance(chunk.score, float) else "n/a"
            context_lines = [
                f"Source [{citation_id}]",
                f"chunk_id: {chunk.id}",
                f"document_id: {chunk.document_id}",
                f"title: {chunk.title}",
                f"source_url: {source_url}",
                f"chunk_location: {chunk.chunk_location or 'unknown'}",
                f"score: {score_text}",
            ]
            if metadata_summary:
                context_lines.append(
                    f"metadata: {json.dumps(metadata_summary, ensure_ascii=False, sort_keys=True)}"
                )
            context_lines.append(f"excerpt: {chunk.text}")
            context_parts.append(
                "\n".join(context_lines)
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
        answer_text, citation_sources = _remap_citations_to_used_chunks(
            answer_text,
            state.get("citation_sources", []),
        )
        return {
            "answer_text": answer_text,
            "citation_sources": citation_sources,
            "answer_usage": usage,
        }


def _summarize_metadata_for_prompt(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}

    keys = (
        "chunk_index",
        "file_name",
        "file_path",
        "page_number",
        "source_format",
    )
    summary: dict[str, Any] = {}
    for key in keys:
        value = metadata.get(key)
        if value in (None, "", []):
            continue
        summary[key] = value
    return summary


_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _candidate_top_k(value: Any, *, default: int) -> int:
    try:
        parsed = int(default if value is None else value)
    except (TypeError, ValueError):
        return max(0, min(int(default), 12))
    return max(0, min(parsed, 12))


def _remap_citations_to_used_chunks(
    answer_text: str, citation_sources: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    if not answer_text or not citation_sources:
        return answer_text, citation_sources

    ordered_ids: list[int] = []
    for match in _CITATION_PATTERN.finditer(answer_text):
        for raw_part in match.group(1).split(","):
            try:
                citation_id = int(raw_part.strip())
            except ValueError:
                continue
            if 1 <= citation_id <= len(citation_sources) and citation_id not in ordered_ids:
                ordered_ids.append(citation_id)

    if not ordered_ids:
        return answer_text, []

    remapped_sources: list[dict[str, Any]] = []
    remap = {old_id: new_id for new_id, old_id in enumerate(ordered_ids, start=1)}

    for old_id in ordered_ids:
        source = CitationSource.model_validate(citation_sources[old_id - 1])
        remapped_sources.append(
            source.model_copy(update={"citation_id": remap[old_id]}).model_dump()
        )

    def replace_match(match: re.Match[str]) -> str:
        remapped_ids: list[str] = []
        for raw_part in match.group(1).split(","):
            try:
                citation_id = int(raw_part.strip())
            except ValueError:
                continue
            if citation_id in remap:
                remapped_ids.append(str(remap[citation_id]))
        if not remapped_ids:
            return ""
        return "[" + ", ".join(remapped_ids) + "]"

    return _CITATION_PATTERN.sub(replace_match, answer_text), remapped_sources
