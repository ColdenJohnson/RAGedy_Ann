from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import cohere
from qdrant_client import QdrantClient, models

from .schemas import RetrievedChunk
from .settings import Settings

logger = logging.getLogger("uvicorn.error")

DENSE_VECTOR_NAME = "dense"
LEXICAL_VECTOR_NAME = "lexical"
LEXICAL_MODEL_NAME = "Qdrant/bm25"
LEXICAL_MODEL_OPTIONS = {
    "language": "none",
    "tokenizer": "multilingual",
    "ascii_folding": True,
}
RRF_RANK_CONSTANT = 60


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _lexical_document(text: str) -> models.Document:
    return models.Document(
        text=text,
        model=LEXICAL_MODEL_NAME,
        options=dict(LEXICAL_MODEL_OPTIONS),
    )


def _lexical_index_text(*, title: str | None, text: str) -> str:
    parts = [part.strip() for part in (title or "", text) if part and str(part).strip()]
    return "\n\n".join(parts)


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
            cloud_inference=True,
        )

    def ensure_collection(self, *, recreate: bool = False) -> None:
        exists = self._client.collection_exists(self._settings.qdrant_collection_name)
        if exists and recreate:
            self._client.delete_collection(self._settings.qdrant_collection_name)
            exists = False

        if exists:
            self._ensure_payload_indexes()
            return

        self._client.create_collection(
            collection_name=self._settings.qdrant_collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._settings.qdrant_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                LEXICAL_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        self._ensure_payload_indexes()

    def collection_exists(self) -> bool:
        return self._client.collection_exists(self._settings.qdrant_collection_name)

    def _ensure_payload_indexes(self) -> None:
        for field_name in ("document_id", "doc_type", "chunk_type"):
            self._client.create_payload_index(
                collection_name=self._settings.qdrant_collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    def search_dense(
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
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )
        return _points_to_retrieved_chunks(response.points)

    def search_lexical(
        self,
        *,
        query_text: str,
        filters: dict[str, Any],
        top_k: int,
    ) -> list[RetrievedChunk]:
        query_filter = _build_qdrant_filter(filters)
        response = self._client.query_points(
            collection_name=self._settings.qdrant_collection_name,
            query=_lexical_document(query_text),
            using=LEXICAL_VECTOR_NAME,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return _points_to_retrieved_chunks(response.points)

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


def _points_to_retrieved_chunks(results: Sequence[models.ScoredPoint]) -> list[RetrievedChunk]:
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


@dataclass(frozen=True)
class HybridRetrievalRequest:
    query: str
    query_vector: list[float]
    filters: dict[str, Any]
    top_k: int
    k_dense: int
    k_lexical: int


class FusionStrategy(Protocol):
    def fuse(
        self,
        *,
        dense_chunks: Sequence[RetrievedChunk],
        lexical_chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        ...


class ReciprocalRankFusionStrategy:
    def __init__(self, *, rank_constant: int = RRF_RANK_CONSTANT) -> None:
        self._rank_constant = rank_constant

    def fuse(
        self,
        *,
        dense_chunks: Sequence[RetrievedChunk],
        lexical_chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        # TODO: Consider swapping this rank-based fusion step for an LLM reranker
        # once the hybrid candidate generation path is stable in production.
        logger.info(
            "RAG fusion input: %s",
            _json_dump(
                {
                    "fusion_strategy": "rrf",
                    "top_k": top_k,
                    "dense_candidates": _chunk_log_rows(dense_chunks),
                    "lexical_candidates": _chunk_log_rows(lexical_chunks),
                }
            ),
        )
        fused: dict[str, dict[str, Any]] = {}

        self._accumulate(fused, dense_chunks, source_name="dense")
        self._accumulate(fused, lexical_chunks, source_name="lexical")

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                float(item["fusion_score"]),
                int(item["match_count"]),
                -int(item["best_rank"]),
            ),
            reverse=True,
        )

        results: list[RetrievedChunk] = []
        for item in ranked[:top_k]:
            chunk = item["chunk"]
            retrieval_metadata = {
                "fusion_strategy": "rrf",
                "fusion_score": item["fusion_score"],
                "dense_rank": item["dense_rank"],
                "dense_score": item["dense_score"],
                "lexical_rank": item["lexical_rank"],
                "lexical_score": item["lexical_score"],
                "matched_retrievers": item["matched_retrievers"],
            }
            metadata = dict(chunk.metadata)
            metadata["retrieval"] = retrieval_metadata
            results.append(
                chunk.model_copy(
                    update={
                        "score": float(item["fusion_score"]),
                        "metadata": metadata,
                    }
                )
            )

        logger.info(
            "RAG fusion output: %s",
            _json_dump(
                {
                    "fusion_strategy": "rrf",
                    "top_k": top_k,
                    "ranked_candidates": [
                        {
                            "chunk_id": item["chunk"].id,
                            "document_id": item["chunk"].document_id,
                            "title": item["chunk"].title,
                            "fusion_score": item["fusion_score"],
                            "dense_rank": item["dense_rank"],
                            "dense_score": item["dense_score"],
                            "lexical_rank": item["lexical_rank"],
                            "lexical_score": item["lexical_score"],
                            "matched_retrievers": item["matched_retrievers"],
                        }
                        for item in ranked[:top_k]
                    ],
                }
            ),
        )
        return results

    def _accumulate(
        self,
        fused: dict[str, dict[str, Any]],
        chunks: Sequence[RetrievedChunk],
        *,
        source_name: str,
    ) -> None:
        for rank, chunk in enumerate(chunks, start=1):
            item = fused.setdefault(
                chunk.id,
                {
                    "chunk": chunk,
                    "fusion_score": 0.0,
                    "match_count": 0,
                    "best_rank": rank,
                    "dense_rank": None,
                    "dense_score": None,
                    "lexical_rank": None,
                    "lexical_score": None,
                    "matched_retrievers": [],
                },
            )
            item["fusion_score"] += 1.0 / (self._rank_constant + rank)
            item["match_count"] += 1
            item["best_rank"] = min(int(item["best_rank"]), rank)
            if source_name not in item["matched_retrievers"]:
                item["matched_retrievers"].append(source_name)
            item[f"{source_name}_rank"] = rank
            item[f"{source_name}_score"] = chunk.score


class Retriever:
    def __init__(
        self,
        settings: Settings,
        *,
        fusion_strategy: FusionStrategy | None = None,
    ) -> None:
        self._settings = settings
        self.embedder = CohereEmbedder(settings)
        self.store = QdrantChunkStore(settings)
        self._fusion_strategy = fusion_strategy or ReciprocalRankFusionStrategy()

    def retrieve_chunks(
        self,
        query: str,
        filters: dict[str, Any],
        top_k: int,
        *,
        k_dense: int | None = None,
        k_lexical: int | None = None,
    ) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed_texts([query], input_type="search_query")[0]
        request = self._build_hybrid_request(
            query=query,
            query_vector=query_vector,
            filters=filters,
            top_k=top_k,
            k_dense=k_dense,
            k_lexical=k_lexical,
        )
        logger.info(
            "RAG retrieval request: %s",
            _json_dump(
                {
                    "query": request.query,
                    "filters": request.filters,
                    "top_k": request.top_k,
                    "k_dense": request.k_dense,
                    "k_lexical": request.k_lexical,
                }
            ),
        )
        dense_chunks = (
            self.store.search_dense(
                query_vector=request.query_vector,
                filters=request.filters,
                top_k=request.k_dense,
                score_threshold=self._settings.retrieval_score_threshold,
            )
            if request.k_dense > 0
            else []
        )
        lexical_chunks = (
            self.store.search_lexical(
                query_text=request.query,
                filters=request.filters,
                top_k=request.k_lexical,
            )
            if request.k_lexical > 0
            else []
        )
        logger.info(
            "RAG dense candidates: %s",
            _json_dump(_chunk_log_rows(dense_chunks)),
        )
        logger.info(
            "RAG lexical candidates: %s",
            _json_dump(_chunk_log_rows(lexical_chunks)),
        )

        if dense_chunks and lexical_chunks:
            return self._fusion_strategy.fuse(
                dense_chunks=dense_chunks,
                lexical_chunks=lexical_chunks,
                top_k=request.top_k,
            )
        if dense_chunks:
            logger.info(
                "RAG retrieval output: %s",
                _json_dump(
                    {
                        "mode": "dense_only",
                        "returned_chunks": _chunk_log_rows(dense_chunks[: request.top_k]),
                    }
                ),
            )
            return dense_chunks[: request.top_k]
        logger.info(
            "RAG retrieval output: %s",
            _json_dump(
                {
                    "mode": "lexical_only",
                    "returned_chunks": _chunk_log_rows(lexical_chunks[: request.top_k]),
                }
            ),
        )
        return lexical_chunks[: request.top_k]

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
        lexical_text = _lexical_index_text(
            title=_optional_text(payload.get("title")),
            text=str(payload.get("text") or ""),
        )
        return models.PointStruct(
            id=point_id,
            vector={
                DENSE_VECTOR_NAME: list(vector),
                LEXICAL_VECTOR_NAME: _lexical_document(lexical_text),
            },
            payload=payload,
        )

    def _build_hybrid_request(
        self,
        *,
        query: str,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int,
        k_dense: int | None,
        k_lexical: int | None,
    ) -> HybridRetrievalRequest:
        dense_limit = _clamp_candidate_top_k(k_dense, default=top_k)
        lexical_limit = _clamp_candidate_top_k(k_lexical, default=top_k)

        if dense_limit <= 0 and lexical_limit <= 0:
            dense_limit = top_k

        return HybridRetrievalRequest(
            query=query,
            query_vector=query_vector,
            filters=dict(filters),
            top_k=top_k,
            k_dense=dense_limit,
            k_lexical=lexical_limit,
        )


def _clamp_candidate_top_k(value: Any, *, default: int) -> int:
    try:
        parsed = int(default if value is None else value)
    except (TypeError, ValueError):
        return max(0, min(int(default), 12))
    return max(0, min(parsed, 12))


def _chunk_log_rows(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "title": chunk.title,
            "score": chunk.score,
            "chunk_location": chunk.chunk_location,
        }
        for chunk in chunks
    ]


def _json_dump(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, default=str)
