from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, field_validator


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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_dir: str = "/workspace/input"
    file_glob: str = "*"

    unstructured_url: str = "http://unstructured:8000/general/v0/general"
    unstructured_api_key: str | None = None
    unstructured_wait_timeout_seconds: float = 90.0
    request_timeout_seconds: float = 120.0
    pdf_strategy: str = "hi_res"
    pptx_strategy: str = "hi_res"

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "qdrant_collection_diig_rag"
    qdrant_vector_size: int = 1536

    cohere_api_key: str
    cohere_embed_model: str = "embed-v4.0"
    embed_batch_size: int = 32

    chunk_max_characters: int = 1200
    chunk_soft_max_characters: int = 1000
    chunk_overlap: int = 150
    chunk_overlap_all: bool = False
    chunk_multipage_sections: bool = True
    chunk_combine_text_under_n_chars: int = 0

    replace_existing_documents: bool = True

    sync_provider: str = "google_drive"
    sync_poll_seconds: int = 30
    sync_batch_size: int = 100
    sync_debounce_seconds: int = 45
    sync_task_lease_seconds: int = 120
    sync_max_retries: int = 5
    sync_retry_base_seconds: int = 5
    sync_state_db_path: str = "/workspace/state/doc_ingest_sync.db"
    sync_ingest_origin: str = "google_drive_sync"
    sync_queue_claim_limit: int = 50

    sync_google_credentials_json: str | None = None
    sync_google_credentials_path: str | None = None
    sync_google_impersonate_user: str | None = None
    sync_google_folder_id: str | None = None
    sync_google_shared_drive_id: str | None = None
    sync_google_include_shared_drives: bool = True

    @field_validator(
        "input_dir",
        "file_glob",
        "unstructured_url",
        "qdrant_url",
        "qdrant_api_key",
        "qdrant_collection_name",
        "cohere_api_key",
        "cohere_embed_model",
        "pdf_strategy",
        "pptx_strategy",
        "sync_provider",
        "sync_state_db_path",
        "sync_ingest_origin",
    )
    @classmethod
    def _strip_required_values(cls, value: str) -> str:
        text = str(value).strip()
        if not text:
            raise ValueError("must be set")
        return text

    # Treat blank optional credential settings as unset instead of empty strings.
    @field_validator("sync_google_credentials_json", "sync_google_credentials_path", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("chunk_soft_max_characters")
    @classmethod
    def _validate_soft_chunk_size(cls, value: int, info) -> int:
        max_characters = info.data.get("chunk_max_characters")
        if max_characters is not None and value > max_characters:
            raise ValueError("chunk_soft_max_characters must be <= chunk_max_characters")
        return value

    # Reject queue and batch sizes that would make the worker unusable.
    @field_validator("sync_batch_size", "sync_queue_claim_limit")
    @classmethod
    def _validate_positive_sizes(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    # Reject negative timing and retry settings.
    @field_validator(
        "sync_poll_seconds",
        "sync_debounce_seconds",
        "sync_task_lease_seconds",
        "sync_max_retries",
        "sync_retry_base_seconds",
    )
    @classmethod
    def _validate_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be >= 0")
        return value


# Build one shared Settings object from env vars for both one-off ingest and sync.
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        input_dir=os.getenv("DOC_INGEST_INPUT_DIR", "/workspace/input"),
        file_glob=os.getenv("DOC_INGEST_FILE_GLOB", "*"),
        unstructured_url=os.getenv(
            "DOC_INGEST_UNSTRUCTURED_URL",
            "http://unstructured:8000/general/v0/general",
        ),
        unstructured_api_key=os.getenv("DOC_INGEST_UNSTRUCTURED_API_KEY"),
        unstructured_wait_timeout_seconds=_env_float(
            "DOC_INGEST_UNSTRUCTURED_WAIT_TIMEOUT_SECONDS",
            90.0,
        ),
        request_timeout_seconds=_env_float(
            "DOC_INGEST_REQUEST_TIMEOUT_SECONDS",
            _env_float("RAG_REQUEST_TIMEOUT_SECONDS", 120.0),
        ),
        pdf_strategy=os.getenv("DOC_INGEST_PDF_STRATEGY", "hi_res"),
        pptx_strategy=os.getenv("DOC_INGEST_PPTX_STRATEGY", "hi_res"),
        qdrant_url=os.getenv("QDRANT_URL", ""),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection_name=os.getenv(
            "QDRANT_COLLECTION_NAME",
            "qdrant_collection_diig_rag",
        ),
        qdrant_vector_size=_env_int("QDRANT_VECTOR_SIZE", 1536),
        cohere_api_key=os.getenv("COHERE_API_KEY", ""),
        cohere_embed_model=os.getenv("COHERE_EMBED_MODEL", "embed-v4.0"),
        embed_batch_size=_env_int(
            "DOC_INGEST_EMBED_BATCH_SIZE",
            _env_int("COHERE_EMBED_BATCH_SIZE", 32),
        ),
        chunk_max_characters=_env_int("DOC_INGEST_CHUNK_MAX_CHARACTERS", 1200),
        chunk_soft_max_characters=_env_int("DOC_INGEST_CHUNK_SOFT_MAX_CHARACTERS", 1000),
        chunk_overlap=_env_int("DOC_INGEST_CHUNK_OVERLAP", 150),
        chunk_overlap_all=_env_bool("DOC_INGEST_CHUNK_OVERLAP_ALL", False),
        chunk_multipage_sections=_env_bool("DOC_INGEST_CHUNK_MULTIPAGE_SECTIONS", True),
        chunk_combine_text_under_n_chars=_env_int(
            "DOC_INGEST_CHUNK_COMBINE_UNDER_N_CHARS",
            0,
        ),
        replace_existing_documents=_env_bool(
            "DOC_INGEST_REPLACE_EXISTING_DOCUMENTS",
            True,
        ),
        sync_provider=os.getenv("DOC_INGEST_SYNC_PROVIDER", "google_drive"),
        sync_poll_seconds=_env_int("DOC_INGEST_SYNC_POLL_SECONDS", 30),
        sync_batch_size=_env_int("DOC_INGEST_SYNC_BATCH_SIZE", 100),
        sync_debounce_seconds=_env_int("DOC_INGEST_SYNC_DEBOUNCE_SECONDS", 45),
        sync_task_lease_seconds=_env_int("DOC_INGEST_SYNC_TASK_LEASE_SECONDS", 120),
        sync_max_retries=_env_int("DOC_INGEST_SYNC_MAX_RETRIES", 5),
        sync_retry_base_seconds=_env_int("DOC_INGEST_SYNC_RETRY_BASE_SECONDS", 5),
        sync_state_db_path=os.getenv(
            "DOC_INGEST_SYNC_STATE_DB_PATH",
            "/workspace/state/doc_ingest_sync.db",
        ),
        sync_ingest_origin=os.getenv("DOC_INGEST_SYNC_INGEST_ORIGIN", "google_drive_sync"),
        sync_queue_claim_limit=_env_int("DOC_INGEST_SYNC_QUEUE_CLAIM_LIMIT", 50),
        sync_google_credentials_json=os.getenv("DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_JSON"),
        sync_google_credentials_path=os.getenv("DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_PATH"),
        sync_google_impersonate_user=os.getenv("DOC_INGEST_SYNC_GOOGLE_IMPERSONATE_USER"),
        sync_google_folder_id=os.getenv("DOC_INGEST_SYNC_GOOGLE_FOLDER_ID"),
        sync_google_shared_drive_id=os.getenv("DOC_INGEST_SYNC_GOOGLE_SHARED_DRIVE_ID"),
        sync_google_include_shared_drives=_env_bool(
            "DOC_INGEST_SYNC_GOOGLE_INCLUDE_SHARED_DRIVES",
            True,
        ),
    )
