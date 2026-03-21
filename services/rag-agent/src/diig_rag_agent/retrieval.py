from __future__ import annotations

import uuid
from typing import Any, Iterable, Sequence

import cohere
from qdrant_client import QdrantClient, models

from .schemas import RetrievedChunk
from .settings import Settings


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class CohereEmbedder:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = cohere.ClientV2(api_key=settings.cohere_api_key)

    def embed_texts(self, texts: Sequence[str], *, input_type: str) -> list[list[float]]:
        if not texts:
            return []

        response = self._client.embed(
            model=self._settings.cohere_embed_model,
            texts=list(texts),
            input_type=input_type,
            embedding_types=["float"],
            output_dimension=self._settings.qdrant_vector_size,
        )
        embeddings = response.embeddings.float
        return [list(vector) for vector in embeddings]


class QdrantChunkStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=int(settings.request_timeout_seconds),
        )

    def ensure_collection(self, *, recreate: bool = False) -> None:
        exists = self._client.collection_exists(self._settings.qdrant_collection_name)
        if exists and recreate:
            self._client.delete_collection(self._settings.qdrant_collection_name)
            exists = False

        if exists:
            return

        self._client.create_collection(
            collection_name=self._settings.qdrant_collection_name,
            vectors_config=models.VectorParams(
                size=self._settings.qdrant_vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def collection_exists(self) -> bool:
        return self._client.collection_exists(self._settings.qdrant_collection_name)

    def search(
        self,
        *,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int,
        score_threshold: float | None,
    ) -> list[RetrievedChunk]:
        query_filter = _build_qdrant_filter(filters)
        response = self._client.query_points(
            collection_name=self._settings.qdrant_collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )
        results = response.points

        chunks: list[RetrievedChunk] = []
        for result in results:
            payload = result.payload or {}
            metadata = payload.get("metadata")
            acl = payload.get("acl")
            chunks.append(
                RetrievedChunk(
                    id=str(result.id),
                    score=float(result.score) if result.score is not None else None,
                    document_id=str(payload.get("document_id") or result.id),
                    source_url=_optional_text(payload.get("source_url")),
                    title=str(payload.get("title") or payload.get("document_id") or "Untitled document"),
                    chunk_location=_optional_text(payload.get("chunk_location") or payload.get("location")),
                    acl=acl if isinstance(acl, dict) else {},
                    text=str(payload.get("text") or ""),
                    metadata=metadata if isinstance(metadata, dict) else {},
                )
            )

        return chunks

    def upsert_chunks(self, points: Sequence[models.PointStruct]) -> None:
        if not points:
            return
        self._client.upsert(
            collection_name=self._settings.qdrant_collection_name,
            points=list(points),
            wait=True,
        )


def _build_qdrant_filter(filters: dict[str, Any]) -> models.Filter | None:
    if not filters:
        return None

    conditions: list[models.FieldCondition] = []
    for key, value in filters.items():
        if value is None:
            continue

        if isinstance(value, dict):
            if "any" in value and isinstance(value["any"], list):
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=value["any"]),
                    )
                )
                continue
            if "value" in value:
                value = value["value"]
            else:
                continue

        if isinstance(value, list):
            conditions.append(
                models.FieldCondition(
                    key=key,
                    match=models.MatchAny(any=value),
                )
            )
            continue

        conditions.append(
            models.FieldCondition(
                key=key,
                match=models.MatchValue(value=value),
            )
        )

    return models.Filter(must=conditions) if conditions else None


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.embedder = CohereEmbedder(settings)
        self.store = QdrantChunkStore(settings)

    def retrieve_chunks(self, query: str, filters: dict[str, Any], top_k: int) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed_texts([query], input_type="search_query")[0]
        return self.store.search(
            query_vector=query_vector,
            filters=filters,
            top_k=top_k,
            score_threshold=self._settings.retrieval_score_threshold,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embedder.embed_texts(texts, input_type="search_document")

    def make_point(
        self,
        *,
        document_id: str,
        chunk_index: int,
        vector: Sequence[float],
        payload: dict[str, Any],
    ) -> models.PointStruct:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}"))
        return models.PointStruct(id=point_id, vector=list(vector), payload=payload)
