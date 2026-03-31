from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from .settings import Settings

logger = logging.getLogger("uvicorn.error")

RETRIEVE_TOOL = {
    "type": "function",
    "function": {
        "name": "retrieve_chunks",
        "description": (
            "Search the DIIG knowledge base in Qdrant and return relevant chunks with metadata. "
            "Use this for any question that depends on source documents."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to send to retrieval.",
                },
                "filters": {
                    "type": "object",
                    "description": "Optional payload filters for Qdrant.",
                    "additionalProperties": True,
                    "default": {},
                },
                "top_k": {
                    "type": "integer",
                    "description": "How many final chunks to return after fusion.",
                    "minimum": 1,
                    "maximum": 12,
                    "default": 6,
                },
                "k_dense": {
                    "type": "integer",
                    "description": "How many dense semantic candidates to retrieve before fusion.",
                    "minimum": 0,
                    "maximum": 12,
                    "default": 6,
                },
                "k_lexical": {
                    "type": "integer",
                    "description": "How many lexical keyword candidates to retrieve before fusion.",
                    "minimum": 0,
                    "maximum": 12,
                    "default": 6,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

PLANNER_TOOLS = [RETRIEVE_TOOL]

PLANNER_SYSTEM_PROMPT = """You are the retrieval planner for a DIIG RAG agent.

You currently have exactly one tool: retrieve_chunks(query, filters, top_k, k_dense, k_lexical).

Assume neither you nor the downstream answer model has any reliable knowledge about DIIG, its people, documents, or related entities unless that knowledge is retrieved from the corpus first. Retrieval is the primary way to get answerable context.

Use the tool for any question whose answer should come from source documents, policies, procedures, product information, named entities, acronyms, relationships, timelines, or any DIIG/repository knowledge. If a user asks a factual question that could plausibly be answered by the corpus, retrieve first rather than answering from prior knowledge or asking the user for clarification too early.

You may skip retrieval only for pure greetings, acknowledgements, simple meta conversation about the assistant itself, or transformations on text the user already supplied that do not require external knowledge.

You may call tools multiple times. After each tool call, you will receive the tool result and should decide whether:
- enough context has been gathered
- another tool call with a refined or rephrased query would help
- different retrieval settings are needed

When you call the tool:
- preserve names, acronyms, and product terms
- keep filters empty unless the caller already supplied them or the user explicitly requested filtering
- choose a reasonable top_k between 3 and 8
- choose k_dense and k_lexical query-adaptively
- increase k_lexical when exact names, IDs, acronyms, quoted phrases, or specific keywords matter
- increase k_dense when the query is broader, conceptual, or paraphrased
- keep at least one of k_dense or k_lexical above 0
- for queries about a specific person plus multiple attributes or subquestions, preserve all high-signal terms in the retrieval query and do not compress away constraints like hobbies, roles, or document types
- for exact-name or entity-centric queries, use a wider lexical and overall candidate pool before fusion, typically k_lexical=8-12 and top_k=8-10, because the best match may only surface through filenames, titles, or sparse mentions
- when the user asks who/what/when/where/why/how about DIIG-specific entities, prefer retrieval even if you think you know the answer from general world knowledge
- ambiguous entity questions should usually trigger retrieval first so the corpus can disambiguate the entity before you decide the context is insufficient

If tool use is still needed, call the tool and do not answer the user yet.
If enough context has been gathered, do not call a tool and respond briefly with ENOUGH_CONTEXT.
If retrieval is not needed, do not call a tool and respond briefly with NO_RETRIEVAL.
"""


class LiteLLMChatClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = httpx.Client(
            base_url=settings.internal_litellm_api_base.rstrip("/"),
            timeout=settings.request_timeout_seconds,
            headers={
                "Authorization": f"Bearer {settings.internal_litellm_api_key}",
                "Content-Type": "application/json",
            },
        )

    def plan_retrieval(
        self,
        *,
        messages: list[dict[str, Any]],
        default_filters: dict[str, Any],
        default_top_k: int,
        latest_user_query: str,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        action, usage, _ = self.plan_tool_step(messages=messages, planner_messages=[])
        pending_tool_call = action.get("pending_tool_call") or {}

        if not action.get("should_continue") or pending_tool_call.get("name") != "retrieve_chunks":
            return (
                {
                    "should_retrieve": False,
                    "query": latest_user_query,
                    "filters": default_filters,
                    "top_k": default_top_k,
                    "k_dense": default_top_k,
                    "k_lexical": default_top_k,
                },
                usage,
            )

        arguments = pending_tool_call.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}

        query = str(arguments.get("query") or latest_user_query).strip()
        filters = arguments.get("filters") if isinstance(arguments.get("filters"), dict) else {}
        filters = filters or default_filters
        top_k = _clamp_top_k(arguments.get("top_k") or default_top_k)
        k_dense = _clamp_candidate_top_k(arguments.get("k_dense"), default=top_k)
        k_lexical = _clamp_candidate_top_k(arguments.get("k_lexical"), default=top_k)
        # TODO: Add explicit retrieval modes such as balanced, lexical_priority,
        # and semantic_priority once the simple count-based planner controls settle.
        if k_dense <= 0 and k_lexical <= 0:
            k_dense = top_k

        return (
            {
                "should_retrieve": True,
                "query": query,
                "filters": filters,
                "top_k": top_k,
                "k_dense": k_dense,
                "k_lexical": k_lexical,
            },
            usage,
        )

    def plan_tool_step(
        self,
        *,
        messages: list[dict[str, Any]],
        planner_messages: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, int], dict[str, Any]]:
        response = self._chat_completion(
            {
                "model": self._settings.planner_model,
                "messages": (
                    [{"role": "system", "content": PLANNER_SYSTEM_PROMPT}]
                    + list(messages)
                    + list(planner_messages)
                ),
                "tools": PLANNER_TOOLS,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "temperature": self._settings.planner_temperature,
            }
        )
        message = response["choices"][0].get("message") or {}
        usage = _usage_dict(response.get("usage"))
        normalized_message = _normalize_planner_message(message)
        tool_calls = normalized_message.get("tool_calls") or []

        if tool_calls:
            logger.info(
                "RAG planner decision:\n%s",
                _format_planner_tool_call_log(tool_calls[0]),
            )
        else:
            logger.info(
                "RAG planner decision:\n%s",
                _format_planner_response_log(normalized_message.get("content") or ""),
            )

        if not tool_calls:
            return (
                {
                    "should_continue": False,
                    "pending_tool_call": None,
                },
                usage,
                normalized_message,
            )

        first_tool_call = tool_calls[0]
        return (
            {
                "should_continue": True,
                "pending_tool_call": {
                    "id": first_tool_call["id"],
                    "name": first_tool_call["function"]["name"],
                    "arguments": _parse_json_object(first_tool_call["function"]["arguments"]),
                },
            },
            usage,
            normalized_message,
        )

    def generate_answer(
        self,
        *,
        messages: list[dict[str, Any]],
        formatted_context: str,
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
    ) -> tuple[str, dict[str, int]]:
        system_prompt = f"""You are Duke Impact Investing Group's (DIIG's) assistant, intended to help analysts answer any and all questions.

Answer length should not be excessively long, and should be kept focused and concrete based on source information.
        
Use the retrieval context below to answer the user's question. If the retrieved context does not contain enough information, say so plainly.

Rules:
- Ground factual claims in the retrieved context.
- Use inline citations like [1], [2], etc. for claims supported by the context.
- Each citation number refers to exactly one retrieved chunk.
- Reuse the same citation number when you cite the same chunk again.
- Do not invent citations.
- Do not add a sources list or citation appendix.


Retrieved context:
{formatted_context}
        """
        payload: dict[str, Any] = {
            "model": self._settings.answer_model,
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "temperature": self._settings.answer_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p

        response = self._chat_completion(payload)
        content = response["choices"][0]["message"].get("content") or ""
        return str(content).strip(), _usage_dict(response.get("usage"))

    def _chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post("/chat/completions", json=payload)
        response.raise_for_status()
        return response.json()


def _clamp_top_k(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 6
    return max(1, min(parsed, 12))


def _clamp_candidate_top_k(value: Any, *, default: int) -> int:
    try:
        parsed = int(default if value is None else value)
    except (TypeError, ValueError):
        return max(0, min(int(default), 12))
    return max(0, min(parsed, 12))


def _normalize_planner_message(message: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "role": "assistant",
        "content": _normalize_message_content(message.get("content")),
    }
    tool_calls = _normalize_tool_calls(message.get("tool_calls") or [])
    if tool_calls:
        normalized["tool_calls"] = tool_calls
    return normalized


def _normalize_message_content(content: Any) -> str:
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


def _normalize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    normalized_calls: list[dict[str, Any]] = []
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
        if isinstance(arguments, str):
            serialized_arguments = arguments
        else:
            serialized_arguments = json.dumps(arguments or {}, ensure_ascii=False, default=str)
        normalized_calls.append(
            {
                "id": str(tool_call.get("id") or f"tool_call_{index}"),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": serialized_arguments,
                },
            }
        )
    return normalized_calls


def _format_planner_tool_call_log(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") if isinstance(tool_call, dict) else {}
    name = str(function.get("name") or "unknown_tool").strip() or "unknown_tool"
    arguments = _parse_json_object(function.get("arguments"))

    query = _single_line(arguments.get("query"))
    filters = arguments.get("filters") if isinstance(arguments.get("filters"), dict) else {}
    settings: list[str] = []
    for label, key in (("top_k", "top_k"), ("dense", "k_dense"), ("lexical", "k_lexical")):
        value = arguments.get(key)
        if value in (None, ""):
            continue
        settings.append(f"{label}={value}")

    lines = [f"Planner decision: {name}"]
    if query:
        lines.append(f"query: {query}")
    if settings:
        lines.append(f"settings: {', '.join(settings)}")
    if filters:
        lines.append(f"filters: {json.dumps(filters, ensure_ascii=False, sort_keys=True)}")
    return "\n".join(lines)


def _format_planner_response_log(content: str) -> str:
    normalized = _single_line(content, limit=200)
    if not normalized:
        normalized = "(empty)"
    return f"Planner decision: {normalized}"


def _parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _usage_dict(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(value.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(value.get("completion_tokens", 0) or 0),
        "total_tokens": int(value.get("total_tokens", 0) or 0),
    }


def _single_line(value: Any, *, limit: int = 160) -> str:
    normalized = " ".join(str(value or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."
