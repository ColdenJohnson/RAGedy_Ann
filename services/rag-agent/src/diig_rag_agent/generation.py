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

PLANNER_SYSTEM_PROMPT = """You are the retrieval planner for a DIIG RAG agent.

You have exactly one tool: retrieve_chunks(query, filters, top_k, k_dense, k_lexical).

Use the tool for factual questions that depend on source documents, policies, procedures, product information, or any repository knowledge. You may skip retrieval only for pure greetings, acknowledgements, or simple meta conversation that does not require external knowledge.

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

If retrieval is needed, call the tool and do not answer the user yet.
If retrieval is not needed, respond briefly with NO_RETRIEVAL.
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
        response = self._chat_completion(
            {
                "model": self._settings.generation_model, # TODO: change this model to something smaller/cheaper
                "messages": [{"role": "system", "content": PLANNER_SYSTEM_PROMPT}] + messages,
                "tools": [RETRIEVE_TOOL],
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "temperature": self._settings.planner_temperature,
            }
        )
        message = response["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        usage = _usage_dict(response.get("usage"))

        if tool_calls:
            logger.info(
                "RAG planner tool calls: %s",
                json.dumps(tool_calls, ensure_ascii=False, default=str),
            )

        if not tool_calls:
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

        raw_arguments = tool_calls[0]["function"].get("arguments") or "{}"
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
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
            "model": self._settings.generation_model,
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


def _usage_dict(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(value.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(value.get("completion_tokens", 0) or 0),
        "total_tokens": int(value.get("total_tokens", 0) or 0),
    }

