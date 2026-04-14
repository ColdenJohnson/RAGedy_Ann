from __future__ import annotations

import uuid
from typing import Any, Iterable, Sequence

import cohere
from qdrant_client import QdrantClient, models

from .settings import Settings

DENSE_VECTOR_NAME = "dense"
LEXICAL_VECTOR_NAME = "lexical"
LEXICAL_MODEL_NAME = "Qdrant/bm25"
LEXICAL_MODEL_OPTIONS = {
    "language": "none",
    "tokenizer": "multilingual",
    "ascii_folding": True,
}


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

        embeddings: list[list[float]] = []
        for batch in _batched(texts, self._settings.embed_batch_size):
            response = self._client.embed(
                model=self._settings.cohere_embed_model,
                texts=list(batch),
                input_type=input_type,
                embedding_types=["float"],
                output_dimension=self._settings.qdrant_vector_size,
            )
            embeddings.extend(list(vector) for vector in response.embeddings.float)
        return embeddings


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

        if not exists:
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

    # Create the payload indexes the sync worker relies on for targeted deletes and filters.
    def _ensure_payload_indexes(self) -> None:
        for field_name in (
            "document_id",
            "doc_type",
            "chunk_type",
            "source_provider",
            "source_file_id",
            "ingest_origin",
        ):
            self._client.create_payload_index(
                collection_name=self._settings.qdrant_collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    def delete_document(self, document_id: str) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )
        )
        self._client.delete(
            collection_name=self._settings.qdrant_collection_name,
            points_selector=selector,
            wait=True,
        )

    # Remove only the chunks that came from one synced source file.
    def delete_source_file_chunks(
        self,
        *,
        source_provider: str,
        source_file_id: str,
        ingest_origin: str,
    ) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_provider",
                        match=models.MatchValue(value=source_provider),
                    ),
                    models.FieldCondition(
                        key="source_file_id",
                        match=models.MatchValue(value=source_file_id),
                    ),
                    models.FieldCondition(
                        key="ingest_origin",
                        match=models.MatchValue(value=ingest_origin),
                    ),
                ]
            )
        )
        self._client.delete(
            collection_name=self._settings.qdrant_collection_name,
            points_selector=selector,
            wait=True,
        )

    def upsert_chunks(self, points: Sequence[models.PointStruct]) -> None:
        if not points:
            return
        self._client.upsert(
            collection_name=self._settings.qdrant_collection_name,
            points=list(points),
            wait=True,
        )


def make_point(
    *,
    document_id: str,
    chunk_index: int,
    vector: Sequence[float],
    payload: dict[str, Any],
) -> models.PointStruct:
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}"))
    lexical_text = _lexical_index_text(
        title=str(payload.get("title") or "").strip() or None,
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


def _batched(values: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]
