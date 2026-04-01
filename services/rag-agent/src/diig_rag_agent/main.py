from __future__ import annotations

import html
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from .generation import LiteLLMChatClient
from .graph import RagWorkflow
from .retrieval import Retriever
from .schemas import ChatCompletionRequest, CitationSource
from .settings import Settings, get_settings


def _normalize_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    return str(content)


def _normalize_messages(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    normalized: list[BaseMessage] = []
    for message in messages:
        role = str(message.get("role") or "").strip()
        if not role:
            continue

        content = _normalize_content(message.get("content"))
        name = str(message.get("name")).strip() if isinstance(message.get("name"), str) else None

        if role == "system":
            normalized.append(SystemMessage(content=content, name=name))
            continue
        if role == "user":
            normalized.append(HumanMessage(content=content, name=name))
            continue
        if role == "assistant":
            normalized.append(
                AIMessage(
                    content=content,
                    name=name,
                    tool_calls=_normalize_input_tool_calls(message.get("tool_calls")),
                )
            )
            continue
        if role == "tool":
            tool_call_id = str(message.get("tool_call_id") or "").strip()
            if not tool_call_id:
                continue
            normalized.append(ToolMessage(content=content, tool_call_id=tool_call_id))

    return normalized


def _normalize_input_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(tool_calls, list):
        return []

    normalized: list[dict[str, Any]] = []
    for index, tool_call in enumerate(tool_calls, start=1):
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "").strip()
        if not name:
            continue

        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            parsed_arguments = arguments
        elif isinstance(arguments, str):
            try:
                candidate = json.loads(arguments)
            except json.JSONDecodeError:
                candidate = {}
            parsed_arguments = candidate if isinstance(candidate, dict) else {}
        else:
            parsed_arguments = {}

        normalized.append(
            {
                "id": str(tool_call.get("id") or f"tool_call_{index}"),
                "name": name,
                "args": parsed_arguments,
                "type": "tool_call",
            }
        )
    return normalized


def _latest_user_query(messages: list[BaseMessage]) -> str | None:
    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        content = _normalize_content(message.content)
        if content:
            return content.strip()
    return None


def _extract_filters(request: ChatCompletionRequest) -> dict[str, Any]:
    extra_body = request.extra_body or {}
    metadata = request.metadata or {}

    for container in (extra_body, metadata):
        candidate = container.get("filters")
        if isinstance(candidate, dict):
            return candidate
    return {}


def _extract_top_k(request: ChatCompletionRequest, default_top_k: int) -> int:
    extra_body = request.extra_body or {}
    metadata = request.metadata or {}
    raw_value = extra_body.get("top_k", metadata.get("top_k"))
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        return default_top_k
    return max(1, min(parsed, 12))


def _sum_usage(*usage_items: dict[str, int]) -> dict[str, int]:
    prompt_tokens = sum(item.get("prompt_tokens", 0) for item in usage_items)
    completion_tokens = sum(item.get("completion_tokens", 0) for item in usage_items)
    total_tokens = sum(item.get("total_tokens", 0) for item in usage_items)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _build_completion_payload(
    *,
    request_model: str,
    answer_text: str,
    sources: list[dict[str, Any]],
    usage: dict[str, int],
    created: int,
    completion_id: str,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": request_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                },
                "finish_reason": "stop",
            }
        ],
        "sources": sources,
        "usage": usage,
    }

# TODO: streaming is still synthetic; tool calls are only shown after workflow completion
def _build_streaming_response(
    *,
    request_model: str,
    answer_text: str,
    sources: list[dict[str, Any]],
    created: int,
    completion_id: str,
) -> StreamingResponse:
    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request_model,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "sources": sources,
                },
                "finish_reason": None,
            }
        ],
        "sources": sources,
    }
    content_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request_model,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": answer_text,
                },
                "finish_reason": None,
            }
        ],
    }
    final_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request_model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }

    async def event_stream():
        yield f"data: {json.dumps(first_chunk)}\n\n"
        yield f"data: {json.dumps(content_chunk)}\n\n"
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _prepend_tool_calls_to_answer(answer_text: str, tool_trace: list[dict[str, Any]]) -> str:
    tool_call_blocks = _build_openwebui_tool_call_blocks(tool_trace)
    if not tool_call_blocks:
        return answer_text
    if not answer_text:
        return tool_call_blocks
    return f"{tool_call_blocks}\n\n{answer_text}"


def _build_openwebui_tool_call_blocks(tool_trace: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for index, raw_event in enumerate(tool_trace, start=1):
        if not isinstance(raw_event, dict):
            continue
        call_id = str(raw_event.get("call_id") or f"tool_call_{index}")
        name = str(raw_event.get("name") or "tool")
        arguments = raw_event.get("arguments")
        result = raw_event.get("result")
        blocks.append(
            (
                f'<details type="tool_calls" done="true" id="{_escape_html_attribute(call_id)}" '
                f'name="{_escape_html_attribute(name)}" '
                f'arguments="{_escape_html_attribute(json.dumps(arguments or {}, ensure_ascii=False, default=str))}" '
                f'result="{_escape_html_attribute(json.dumps(result or "", ensure_ascii=False, default=str))}">\n'
                "<summary>Tool Executed</summary>\n"
                "</details>"
            )
        )
    return "\n".join(blocks)


def _escape_html_attribute(value: str) -> str:
    return html.escape(value, quote=True)


def _build_openwebui_sources(citation_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for raw_source in citation_sources:
        citation = CitationSource.model_validate(raw_source)
        display_name = _citation_display_name(citation)
        metadata = {
            "citation_id": citation.citation_id,
            "source": citation.chunk_id,
            "name": display_name,
            "document_id": citation.document_id,
            "chunk_id": citation.chunk_id,
            "chunk_location": citation.chunk_location,
            "title": citation.title,
        }
        if citation.source_url:
            metadata["source_url"] = citation.source_url
        if citation.score is not None:
            metadata["score"] = citation.score
        page = _zero_based_page(citation.metadata)
        if page is not None:
            metadata["page"] = page

        for key in ("file_name", "file_path", "source_format", "chunk_index"):
            value = citation.metadata.get(key)
            if value not in (None, "", []):
                metadata[key] = value

        metadata["debug"] = {
            "citation_id": citation.citation_id,
            "chunk_id": citation.chunk_id,
            "document_id": citation.document_id,
            "title": citation.title,
            "source_url": citation.source_url,
            "chunk_location": citation.chunk_location,
            "score": citation.score,
            "acl": citation.acl,
            "chunk_metadata": citation.metadata,
        }

        sources.append(
            {
                "source": {
                    "id": citation.chunk_id,
                    "name": display_name,
                    "type": "rag_chunk",
                    **({"url": citation.source_url} if citation.source_url else {}),
                },
                "document": [citation.text],
                "metadata": [metadata],
            }
        )

    return sources


def _citation_display_name(citation: CitationSource) -> str:
    title = citation.title.strip() if citation.title.strip() else citation.document_id
    location = (citation.chunk_location or "").strip()
    return f"{title} ({location})" if location else title


def _zero_based_page(metadata: dict[str, Any]) -> int | None:
    raw_page = metadata.get("page_number")
    try:
        page_number = int(raw_page)
    except (TypeError, ValueError):
        return None
    return max(page_number - 1, 0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    retriever = Retriever(settings)
    retriever.store.ensure_collection()
    app.state.settings = settings
    app.state.retriever = retriever
    app.state.workflow = RagWorkflow(
        llm_client=LiteLLMChatClient(settings),
        retriever=retriever,
        max_tool_rounds=settings.planner_max_tool_rounds,
    )
    yield


app = FastAPI(title="DIIG RAG Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready() -> dict[str, Any]:
    retriever: Retriever = app.state.retriever
    settings: Settings = app.state.settings
    return {
        "status": "ok",
        "collection_name": settings.qdrant_collection_name,
        "collection_exists": retriever.store.collection_exists(),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    settings: Settings = app.state.settings
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": settings.service_model_name,
                "object": "model",
                "created": created,
                "owned_by": settings.service_name,
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest):
    settings: Settings = app.state.settings
    workflow: RagWorkflow = app.state.workflow

    normalized_messages = _normalize_messages(request.messages)
    user_query = _latest_user_query(normalized_messages)
    if not user_query:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    filters = _extract_filters(request)
    top_k = _extract_top_k(request, settings.retrieval_top_k)

    try:
        state = workflow.run(
            messages=normalized_messages,
            user_query=user_query,
            filters=filters,
            top_k=top_k,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
        )
    except Exception as exc:  # pragma: no cover - surfaced as API error
        raise HTTPException(status_code=502, detail=f"RAG agent execution failed: {exc}") from exc

    raw_answer_text = str(state.get("answer_text") or "").strip()
    if not raw_answer_text:
        raise HTTPException(status_code=502, detail="RAG agent produced an empty answer.")
    answer_text = _prepend_tool_calls_to_answer(
        raw_answer_text,
        state.get("tool_trace", []),
    )
    sources = _build_openwebui_sources(state.get("citation_sources", []))

    usage = _sum_usage(
        state.get("planner_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
        state.get("answer_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
    )
    created = int(time.time())
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"

    if request.stream:
        return _build_streaming_response(
            request_model=request.model,
            answer_text=answer_text,
            sources=sources,
            created=created,
            completion_id=completion_id,
        )

    payload = _build_completion_payload(
        request_model=request.model,
        answer_text=answer_text,
        sources=sources,
        usage=usage,
        created=created,
        completion_id=completion_id,
    )
    return JSONResponse(payload)
