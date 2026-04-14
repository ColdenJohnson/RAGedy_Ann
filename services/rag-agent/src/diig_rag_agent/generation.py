from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from .settings import Settings

logger = logging.getLogger("uvicorn.error")

PLANNER_SYSTEM_PROMPT = """You are the retrieval planner for a DIIG RAG agent.

You have access to tool-calling. The primary retrieval tool is retrieve_chunks(query, filters, top_k, k_dense, k_lexical), which searches the DIIG knowledge base in Qdrant and returns relevant chunk summaries.

Assume neither you nor the downstream answer model has any reliable knowledge about DIIG, its people, documents, or related entities unless that knowledge is retrieved from the corpus first. Retrieval is the primary way to get answerable context.

Use retrieval for any question whose answer should come from source documents, policies, procedures, product information, named entities, acronyms, relationships, or timelines. If a user asks a factual question that could plausibly be answered by the corpus, retrieve first rather than answering from prior knowledge or asking the user for clarification too early.

You may skip retrieval only for pure greetings, acknowledgements, simple meta conversation about the assistant itself, or transformations on text the user already supplied that do not require external knowledge.

You may call tools multiple times. If multiple tool calls in a single turn would help, you may do that.

When you call retrieval:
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
        common_kwargs = {
            "base_url": settings.internal_litellm_api_base.rstrip("/"),
            "api_key": settings.internal_litellm_api_key,
            "timeout": settings.request_timeout_seconds,
        }
        self._planner_llm = ChatOpenAI(
            model=settings.planner_model,
            temperature=settings.planner_temperature,
            **common_kwargs,
        )
        self._answer_llm = ChatOpenAI(
            model=settings.answer_model,
            temperature=settings.answer_temperature,
            **common_kwargs,
        )

    def plan_tool_step(
        self,
        *,
        messages: list[BaseMessage],
        tools: Sequence[BaseTool],
    ) -> tuple[AIMessage, dict[str, int]]:
        planner = self._planner_llm.bind_tools(list(tools), parallel_tool_calls=True)
        response = planner.invoke([SystemMessage(content=PLANNER_SYSTEM_PROMPT), *messages])
        assistant_message = _ensure_ai_message(response)

        if assistant_message.tool_calls:
            logger.info(
                "RAG planner decision:\n%s",
                _format_planner_tool_call_log(assistant_message.tool_calls),
            )
        else:
            logger.info(
                "RAG planner decision:\n%s",
                _format_planner_response_log(assistant_message.content),
            )

        return assistant_message, _usage_dict(assistant_message)

    def generate_answer(
        self,
        *,
        messages: list[BaseMessage],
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
        override_kwargs: dict[str, Any] = {}
        if temperature is not None:
            override_kwargs["temperature"] = temperature
        if max_tokens is not None:
            override_kwargs["max_tokens"] = max_tokens
        if top_p is not None:
            override_kwargs["top_p"] = top_p

        llm = self._answer_llm.bind(**override_kwargs) if override_kwargs else self._answer_llm
        response = llm.invoke([SystemMessage(content=system_prompt), *messages])
        answer_message = _ensure_ai_message(response)
        return _normalize_message_content(answer_message.content).strip(), _usage_dict(answer_message)


def _ensure_ai_message(message: Any) -> AIMessage:
    if isinstance(message, AIMessage):
        return message
    return AIMessage(content=_normalize_message_content(getattr(message, "content", "")))


def _normalize_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
                continue
            if isinstance(item.get("content"), str):
                parts.append(item["content"])
        return "\n".join(part for part in parts if part)
    return str(content)


def _format_planner_tool_call_log(tool_calls: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, tool_call in enumerate(tool_calls, start=1):
        name = str(tool_call.get("name") or "unknown_tool").strip() or "unknown_tool"
        arguments = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}

        query = _single_line(arguments.get("query"))
        filters = arguments.get("filters") if isinstance(arguments.get("filters"), dict) else {}
        settings: list[str] = []
        for label, key in (("top_k", "top_k"), ("dense", "k_dense"), ("lexical", "k_lexical")):
            value = arguments.get(key)
            if value in (None, ""):
                continue
            settings.append(f"{label}={value}")

        lines.append(f"Planner tool call {index}: {name}")
        if query:
            lines.append(f"query: {query}")
        if settings:
            lines.append(f"settings: {', '.join(settings)}")
        if filters:
            lines.append(f"filters: {filters}")
        if index != len(tool_calls):
            lines.append("")
    return "\n".join(lines)


def _format_planner_response_log(content: Any) -> str:
    normalized = _single_line(_normalize_message_content(content), limit=200)
    if not normalized:
        normalized = "(empty)"
    return f"Planner decision: {normalized}"


def _usage_dict(message: AIMessage) -> dict[str, int]:
    usage_metadata = message.usage_metadata if isinstance(message.usage_metadata, dict) else {}
    if usage_metadata:
        return {
            "prompt_tokens": int(
                usage_metadata.get("input_tokens", usage_metadata.get("prompt_tokens", 0)) or 0
            ),
            "completion_tokens": int(
                usage_metadata.get("output_tokens", usage_metadata.get("completion_tokens", 0)) or 0
            ),
            "total_tokens": int(usage_metadata.get("total_tokens", 0) or 0),
        }

    response_metadata = (
        message.response_metadata if isinstance(message.response_metadata, dict) else {}
    )
    token_usage = response_metadata.get("token_usage") if isinstance(response_metadata, dict) else {}
    if isinstance(token_usage, dict):
        prompt_tokens = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)) or 0)
        completion_tokens = int(
            token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)) or 0
        )
        total_tokens = int(token_usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _single_line(value: Any, *, limit: int = 160) -> str:
    normalized = " ".join(str(value or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."
