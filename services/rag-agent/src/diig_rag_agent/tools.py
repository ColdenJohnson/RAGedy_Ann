from __future__ import annotations

import json
from typing import Annotated, Any

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState
from pydantic import Field

from .retrieval import Retriever
from .schemas import RetrievedChunk


def build_rag_tools(retriever: Retriever) -> list[BaseTool]:
    @tool(response_format="content_and_artifact", parse_docstring=True)
    def retrieve_chunks(
        query: Annotated[str, Field(description="The search query to send to DIIG retrieval.")],
        filters: Annotated[
            dict[str, Any] | None,
            Field(description="Optional payload filters for Qdrant."),
        ] = None,
        top_k: Annotated[
            int | None,
            Field(ge=1, le=12, description="How many final chunks to return after fusion."),
        ] = None,
        k_dense: Annotated[
            int | None,
            Field(
                ge=0,
                le=12,
                description="How many dense semantic candidates to retrieve before fusion.",
            ),
        ] = None,
        k_lexical: Annotated[
            int | None,
            Field(
                ge=0,
                le=12,
                description="How many lexical keyword candidates to retrieve before fusion.",
            ),
        ] = None,
        state: Annotated[dict[str, Any] | None, InjectedState] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Search the DIIG knowledge base in Qdrant and return relevant chunk summaries.

        Args:
            query: The search query to send to DIIG retrieval.
            filters: Optional payload filters for Qdrant.
            top_k: How many final chunks to return after fusion.
            k_dense: How many dense semantic candidates to retrieve before fusion.
            k_lexical: How many lexical keyword candidates to retrieve before fusion.
        """

        injected_state = state if isinstance(state, dict) else {}
        requested_filters = (
            injected_state.get("requested_filters", {})
            if isinstance(injected_state.get("requested_filters"), dict)
            else {}
        )
        requested_top_k = _clamp_top_k(injected_state.get("requested_top_k"), default=6)

        normalized_filters = filters if isinstance(filters, dict) and filters else requested_filters
        normalized_top_k = _clamp_top_k(top_k, default=requested_top_k)
        normalized_k_dense = _candidate_top_k(k_dense, default=normalized_top_k)
        normalized_k_lexical = _candidate_top_k(k_lexical, default=normalized_top_k)
        if normalized_k_dense <= 0 and normalized_k_lexical <= 0:
            normalized_k_dense = normalized_top_k

        chunks = retriever.retrieve_chunks(
            query,
            normalized_filters,
            normalized_top_k,
            k_dense=normalized_k_dense,
            k_lexical=normalized_k_lexical,
        )
        planner_result = _build_retrieve_tool_result(
            query=query,
            filters=normalized_filters,
            top_k=normalized_top_k,
            k_dense=normalized_k_dense,
            k_lexical=normalized_k_lexical,
            chunks=chunks,
        )
        artifact = {
            **planner_result,
            "retrieved_chunks": [chunk.model_dump() for chunk in chunks],
        }
        return json.dumps(planner_result, ensure_ascii=False, default=str), artifact

    return [retrieve_chunks]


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


def _snippet(text: str, *, limit: int = 400) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."
