from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    service_name: str = "diig-rag-agent"
    service_model_name: str = "diig-rag-agent"

    internal_litellm_api_base: str = "http://litellm:4000/v1"
    internal_litellm_api_key: str
    planner_model: str = "claude-haiku-4-5-20251001"
    answer_model: str = "claude-sonnet-4-5-20250929"

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "qdrant_collection_diig_rag"

    cohere_api_key: str
    cohere_embed_model: str = "embed-v4.0"
    qdrant_vector_size: int = 1536

    retrieval_top_k: int = 6
    retrieval_score_threshold: float | None = None
    chunk_size: int = 1200
    chunk_overlap: int = 200
    embed_batch_size: int = 32

    request_timeout_seconds: float = 120.0
    planner_temperature: float = 0.0
    planner_max_tool_rounds: int = 4
    answer_temperature: float = 0.2

    @field_validator(
        "internal_litellm_api_key",
        "qdrant_url",
        "qdrant_api_key",
        "cohere_api_key",
    )
    @classmethod
    def _validate_required(cls, value: str) -> str:
        if not value or not str(value).strip():
            raise ValueError("must be set")
        return str(value).strip()

    @field_validator("qdrant_collection_name", "planner_model", "answer_model", "cohere_embed_model")
    @classmethod
    def _strip_values(cls, value: str) -> str:
        return value.strip()

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    @field_validator("planner_max_tool_rounds")
    @classmethod
    def _validate_planner_max_tool_rounds(cls, value: int) -> int:
        if value < 1:
            raise ValueError("planner_max_tool_rounds must be at least 1")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        service_name=os.getenv("RAG_AGENT_SERVICE_NAME", "diig-rag-agent"),
        service_model_name=os.getenv("RAG_AGENT_MODEL_NAME", "diig-rag-agent"),
        internal_litellm_api_base=os.getenv("LITELLM_INTERNAL_API_BASE", "http://litellm:4000/v1"),
        internal_litellm_api_key=os.getenv("LITELLM_MASTER_KEY") or os.getenv("OPENAI_API_KEY") or "",
        planner_model=os.getenv(
            "RAG_PLANNER_MODEL",
            os.getenv("RAG_GENERATION_MODEL", "claude-haiku-4-5-20251001"),
        ),
        answer_model=os.getenv(
            "RAG_ANSWER_MODEL",
            os.getenv("RAG_GENERATION_MODEL", "claude-sonnet-4-5-20250929"),
        ),
        qdrant_url=os.getenv("QDRANT_URL", ""),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection_name=os.getenv("QDRANT_COLLECTION_NAME", "qdrant_collection_diig_rag"),
        cohere_api_key=os.getenv("COHERE_API_KEY", ""),
        cohere_embed_model=os.getenv("COHERE_EMBED_MODEL", "embed-v4.0"),
        qdrant_vector_size=_env_int("QDRANT_VECTOR_SIZE", 1536),
        retrieval_top_k=_env_int("RAG_RETRIEVAL_TOP_K", 6),
        retrieval_score_threshold=(
            _env_float("RAG_RETRIEVAL_SCORE_THRESHOLD", 0.0)
            if os.getenv("RAG_RETRIEVAL_SCORE_THRESHOLD")
            else None
        ),
        chunk_size=_env_int("RAG_CHUNK_SIZE", 1200),
        chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 200),
        embed_batch_size=_env_int("COHERE_EMBED_BATCH_SIZE", 32),
        request_timeout_seconds=_env_float("RAG_REQUEST_TIMEOUT_SECONDS", 120.0),
        planner_temperature=_env_float("RAG_PLANNER_TEMPERATURE", 0.0),
        planner_max_tool_rounds=_env_int("RAG_PLANNER_MAX_TOOL_ROUNDS", 4),
        answer_temperature=_env_float("RAG_ANSWER_TEMPERATURE", 0.2),
    )
