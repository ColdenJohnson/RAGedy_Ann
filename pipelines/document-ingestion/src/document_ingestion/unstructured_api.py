from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .settings import Settings

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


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

    def partition_docx(self, file_path: Path) -> list[dict[str, Any]]:
        headers = {"accept": "application/json"}
        if self._settings.unstructured_api_key:
            headers["unstructured-api-key"] = self._settings.unstructured_api_key

        with file_path.open("rb") as handle:
            files = {
                "files": (file_path.name, handle, DOCX_MIME_TYPE),
            }
            try:
                response = httpx.post(
                    self._settings.unstructured_url,
                    headers=headers,
                    files=files,
                    timeout=self._settings.request_timeout_seconds,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                body = exc.response.text[:500]
                raise RuntimeError(
                    f"Unstructured request failed for {file_path.name} "
                    f"with status {exc.response.status_code}: {body}"
                ) from exc
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"Unable to reach the Unstructured API for {file_path.name}: {exc}"
                ) from exc

        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Unstructured response for {file_path.name}")

        return [item for item in payload if isinstance(item, dict)]
