from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    user: str | None = None
    extra_body: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class RetrievedChunk(BaseModel):
    id: str
    score: float | None = None
    document_id: str
    source_url: str | None = None
    title: str
    chunk_location: str | None = None
    acl: dict[str, Any] = Field(default_factory=dict)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class CitationSource(BaseModel):
    citation_id: int
    chunk_id: str
    document_id: str
    title: str
    source_url: str | None = None
    chunk_location: str | None = None
    acl: dict[str, Any] = Field(default_factory=dict)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None


class RetrievalPlan(BaseModel):
    should_retrieve: bool = False
    query: str
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = 6
    k_dense: int = 6
    k_lexical: int = 6
