from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import httpx

from .settings import Settings

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME_TYPE = "application/pdf"
PPTX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


class UnstructuredClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def wait_until_ready(self) -> None:
        endpoint = urlsplit(self._settings.unstructured_url)
        health_url = f"{endpoint.scheme}://{endpoint.netloc}/"
        deadline = time.monotonic() + self._settings.unstructured_wait_timeout_seconds
        last_error: Exception | None = None

        while time.monotonic() < deadline:
            try:
                response = httpx.get(health_url, timeout=5.0)
                if response.status_code < 500:
                    return
            except httpx.HTTPError as exc:
                last_error = exc
            time.sleep(2.0)

        if last_error is not None:
            raise RuntimeError(
                "Timed out waiting for the Unstructured API "
                f"at {health_url}: {last_error}"
            ) from last_error
        raise RuntimeError(f"Timed out waiting for the Unstructured API at {health_url}")

    # Keep the file-path API for local ingest while routing work through the byte-based path.
    def partition_file(
        self,
        file_path: Path,
        *,
        mime_type: str,
        strategy: str | None = None,
        extract_image_block_types: Sequence[str] | None = None,
        extra_fields: Sequence[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        with file_path.open("rb") as handle:
            file_bytes = handle.read()
        return self.partition_bytes(
            file_bytes=file_bytes,
            file_name=file_path.name,
            mime_type=mime_type,
            strategy=strategy,
            extract_image_block_types=extract_image_block_types,
            extra_fields=extra_fields,
        )

    # Send in-memory file bytes to Unstructured so sync can ingest Drive downloads without temp files.
    def partition_bytes(
        self,
        *,
        file_bytes: bytes,
        file_name: str,
        mime_type: str,
        strategy: str | None = None,
        extract_image_block_types: Sequence[str] | None = None,
        extra_fields: Sequence[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        headers = {"accept": "application/json"}
        if self._settings.unstructured_api_key:
            headers["unstructured-api-key"] = self._settings.unstructured_api_key

        data: dict[str, str | list[str]] = {"content_type": mime_type}
        if strategy:
            data["strategy"] = strategy
        block_types = [str(block_type) for block_type in extract_image_block_types or ()]
        if block_types:
            data["extract_image_block_types"] = block_types
        for key, value in extra_fields or ():
            existing_value = data.get(key)
            if existing_value is None:
                data[key] = value
            elif isinstance(existing_value, list):
                existing_value.append(value)
            else:
                data[key] = [existing_value, value]

        files = {
            "files": (file_name, io.BytesIO(file_bytes), mime_type),
        }
        try:
            response = httpx.post(
                self._settings.unstructured_url,
                headers=headers,
                files=files,
                data=data,
                timeout=self._settings.request_timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise RuntimeError(
                f"Unstructured request failed for {file_name} "
                f"with status {exc.response.status_code}: {body}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Unable to reach the Unstructured API for {file_name}: {exc}"
            ) from exc

        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Unstructured response for {file_name}")

        return [item for item in payload if isinstance(item, dict)]
