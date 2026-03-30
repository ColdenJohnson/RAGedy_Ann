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
    planner_messages: list[dict[str, Any]]
    pending_tool_call: dict[str, Any] | None
    tool_round_count: int
    retrieval_round_count: int
    tool_trace: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    formatted_context: str
    citation_sources: list[dict[str, Any]]
    answer_text: str
    planner_usage: dict[str, int]
    answer_usage: dict[str, int]


class RagWorkflow:
    def __init__(
        self,
        llm_client: LiteLLMChatClient,
        retriever: Retriever,
        *,
        max_tool_rounds: int = 4,
    ) -> None:
        self._llm_client = llm_client
        self._retriever = retriever
        self._max_tool_rounds = max(1, int(max_tool_rounds))
        self._tool_executors = {
            "retrieve_chunks": self._execute_retrieve_chunks_tool,
        }

        graph = StateGraph(RagGraphState)
        graph.add_node("plan_tool_step", self._plan_tool_step)
        graph.add_node("execute_tool", self._execute_tool)
        graph.add_node("format_context", self._format_context)
        graph.add_node("generate_answer", self._generate_answer)

        graph.add_edge(START, "plan_tool_step")
        graph.add_conditional_edges(
            "plan_tool_step",
            self._route_after_plan_tool_step,
            {
                "execute_tool": "execute_tool",
                "format_context": "format_context",
                "answer": "generate_answer",
            },
        )
        graph.add_conditional_edges(
            "execute_tool",
            self._route_after_execute_tool,
            {
                "continue": "plan_tool_step",
                "format_context": "format_context",
                "answer": "generate_answer",
            },
        )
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
            "planner_messages": [],
            "pending_tool_call": None,
            "tool_round_count": 0,
            "retrieval_round_count": 0,
            "tool_trace": [],
            "formatted_context": "No retrieval context was used.",
            "citation_sources": [],
            "retrieved_chunks": [],
            "answer_text": "",
            "planner_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "answer_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        return self._graph.invoke(initial_state)

    def _plan_tool_step(self, state: RagGraphState) -> dict[str, Any]:
        action, usage, assistant_message = self._llm_client.plan_tool_step(
            messages=state["messages"],
            planner_messages=state.get("planner_messages", []),
        )
        planner_messages = list(state.get("planner_messages", []))
        if assistant_message:
            planner_messages.append(assistant_message)
        return {
            "pending_tool_call": action.get("pending_tool_call"),
            "planner_messages": planner_messages,
            "planner_usage": _sum_usage_dicts(
                state.get("planner_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
                usage,
            ),
        }

    def _route_after_plan_tool_step(self, state: RagGraphState) -> str:
        if state.get("pending_tool_call"):
            return "execute_tool"
        if int(state.get("retrieval_round_count", 0) or 0) > 0:
            return "format_context"
        return "answer"

    def _execute_tool(self, state: RagGraphState) -> dict[str, Any]:
        pending_tool_call = state.get("pending_tool_call") or {}
        tool_name = str(pending_tool_call.get("name") or "").strip()
        tool_call_id = str(pending_tool_call.get("id") or "tool_call_1")
        arguments = pending_tool_call.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}

        tool_result, tool_updates = self._dispatch_tool(
            state=state,
            tool_name=tool_name,
            arguments=arguments,
        )
        planner_messages = list(state.get("planner_messages", []))
        planner_messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(tool_result, ensure_ascii=False, default=str),
            }
        )
        updates: dict[str, Any] = {
            "planner_messages": planner_messages,
            "pending_tool_call": None,
            "tool_round_count": int(state.get("tool_round_count", 0) or 0) + 1,
            "tool_trace": list(state.get("tool_trace", []))
            + [
                _tool_trace_entry(
                    call_id=tool_call_id,
                    name=tool_name,
                    arguments=arguments,
                    result=tool_result,
                )
            ],
        }
        updates.update(tool_updates)
        return updates

    def _route_after_execute_tool(self, state: RagGraphState) -> str:
        if int(state.get("tool_round_count", 0) or 0) >= self._max_tool_rounds:
            if int(state.get("retrieval_round_count", 0) or 0) > 0:
                return "format_context"
            return "answer"
        return "continue"

    def _dispatch_tool(
        self,
        *,
        state: RagGraphState,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        executor = self._tool_executors.get(tool_name)
        if executor is None:
            logger.warning("RAG planner requested unsupported tool: %s", tool_name or "unknown")
            return (
                {
                    "tool": tool_name or "unknown",
                    "error": f"Unsupported tool: {tool_name or 'unknown'}",
                },
                {},
            )
        return executor(state=state, arguments=arguments)

    def _execute_retrieve_chunks_tool(
        self,
        *,
        state: RagGraphState,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        query = str(arguments.get("query") or state["user_query"]).strip() or state["user_query"]
        filters = arguments.get("filters") if isinstance(arguments.get("filters"), dict) else {}
        filters = filters or state["requested_filters"]
        top_k = _clamp_top_k(arguments.get("top_k"), default=state["requested_top_k"])
        k_dense = _candidate_top_k(arguments.get("k_dense"), default=top_k)
        k_lexical = _candidate_top_k(arguments.get("k_lexical"), default=top_k)
        if k_dense <= 0 and k_lexical <= 0:
            k_dense = top_k

        chunks = self._retriever.retrieve_chunks(
            query,
            filters,
            top_k,
            k_dense=k_dense,
            k_lexical=k_lexical,
        )
        retrieval_round = int(state.get("retrieval_round_count", 0) or 0) + 1
        logger.info(
            "RAG retrieval round:\n%s",
            _format_retrieval_round_log(
                retrieval_round=retrieval_round,
                query=query,
                filters=filters,
                top_k=top_k,
                k_dense=k_dense,
                k_lexical=k_lexical,
                chunks=chunks,
            ),
        )
        return (
            _build_retrieve_tool_result(
                query=query,
                filters=filters,
                top_k=top_k,
                k_dense=k_dense,
                k_lexical=k_lexical,
                chunks=chunks,
            ),
            {
                "retrieved_chunks": _merge_retrieved_chunks(
                    state.get("retrieved_chunks", []),
                    [chunk.model_dump() for chunk in chunks],
                ),
                "retrieval_round_count": retrieval_round,
            },
        )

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

            context_parts.append(_format_context_chunk(citation_id, chunk))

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


def _clamp_top_k(value: Any, *, default: int) -> int:
    try:
        parsed = int(default if value is None else value)
    except (TypeError, ValueError):
        return max(1, min(int(default), 12))
    return max(1, min(parsed, 12))


def _sum_usage_dicts(*usage_items: dict[str, int]) -> dict[str, int]:
    return {
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage_items),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in usage_items),
        "total_tokens": sum(item.get("total_tokens", 0) for item in usage_items),
    }


def _merge_retrieved_chunks(
    existing_chunks: list[dict[str, Any]],
    new_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(existing_chunks)
    seen_ids = {
        str(chunk.get("id"))
        for chunk in merged
        if isinstance(chunk, dict) and chunk.get("id")
    }
    for chunk in new_chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_id = str(chunk.get("id") or "").strip()
        if not chunk_id or chunk_id in seen_ids:
            continue
        merged.append(chunk)
        seen_ids.add(chunk_id)
    return merged


def _build_retrieve_tool_result(
    *,
    query: str,
    filters: dict[str, Any],
    top_k: int,
    k_dense: int,
    k_lexical: int,
    chunks: list[RetrievedChunk],
) -> dict[str, Any]:
    return {
        "tool": "retrieve_chunks",
        "query": query,
        "filters": filters,
        "top_k": top_k,
        "k_dense": k_dense,
        "k_lexical": k_lexical,
        "signals": {
            "returned_chunk_count": len(chunks),
            "unique_document_count": len({chunk.document_id for chunk in chunks}),
            "has_results": bool(chunks),
        },
        "returned_chunks": [
            _planner_chunk_summary(index=index, chunk=chunk)
            for index, chunk in enumerate(chunks, start=1)
        ],
    }


def _planner_chunk_summary(*, index: int, chunk: RetrievedChunk) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "rank": index,
        "chunk_id": chunk.id,
        "title": chunk.title,
        "snippet": _snippet(chunk.text, limit=160),
    }
    if chunk.chunk_location:
        summary["chunk_location"] = chunk.chunk_location
    return summary


def _format_retrieval_round_log(
    *,
    retrieval_round: int,
    query: str,
    filters: dict[str, Any],
    top_k: int,
    k_dense: int,
    k_lexical: int,
    chunks: list[RetrievedChunk],
) -> str:
    lines = [
        f"Planner retrieval {retrieval_round}",
        f"query: {_snippet(query, limit=200)}",
        f"settings: top_k={top_k}, dense={k_dense}, lexical={k_lexical}",
        f"results: {len(chunks)} chunk(s), {len({chunk.document_id for chunk in chunks})} document(s)",
    ]
    if filters:
        lines.append(f"filters: {json.dumps(filters, ensure_ascii=False, sort_keys=True)}")
    for index, chunk in enumerate(chunks, start=1):
        lines.extend(["", _format_chunk_preview(index=index, chunk=chunk)])
    return "\n".join(lines)


def _format_context_chunk(citation_id: int, chunk: RetrievedChunk) -> str:
    title = (chunk.title or "").strip() or chunk.document_id
    lines = [
        f"Source [{citation_id}]: {title}",
        f"chunk_id: {chunk.id}",
    ]

    location = _context_location(chunk)
    if location:
        lines.append(f"location: {location}")

    lines.extend(["", str(chunk.text or "").strip()])
    return "\n".join(lines)


def _format_chunk_preview(*, index: int, chunk: RetrievedChunk) -> str:
    title = (chunk.title or "").strip() or chunk.document_id
    lines = [f"Chunk {index}: {title}"]
    if chunk.chunk_location:
        lines.append(f"location: {chunk.chunk_location}")
    lines.append(_snippet(chunk.text, limit=180))
    return "\n".join(lines)


def _context_location(chunk: RetrievedChunk) -> str:
    if chunk.chunk_location:
        return chunk.chunk_location
    metadata = _summarize_metadata_for_prompt(chunk.metadata)
    page_number = metadata.get("page_number")
    file_name = metadata.get("file_name")
    parts: list[str] = []
    if page_number not in (None, ""):
        parts.append(f"page {page_number}")
    if file_name not in (None, ""):
        parts.append(str(file_name))
    return " | ".join(parts)
def _snippet(text: str, *, limit: int = 400) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def _tool_trace_entry(
    *,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "name": name or "unknown_tool",
        "arguments": dict(arguments),
        "result": result,
    }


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
