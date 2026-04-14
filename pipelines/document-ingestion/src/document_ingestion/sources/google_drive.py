from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..settings import Settings
from ..unstructured_api import DOCX_MIME_TYPE, PDF_MIME_TYPE, PPTX_MIME_TYPE
from .base import SourceChange, SourceChangeBatch, SourceDocument

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
GOOGLE_SLIDE_MIME = "application/vnd.google-apps.presentation"
GOOGLE_DRAWING_MIME = "application/vnd.google-apps.drawing"

GOOGLE_EXPORT_MIME_BY_SOURCE: dict[str, str] = {
    GOOGLE_DOC_MIME: DOCX_MIME_TYPE,
    GOOGLE_SHEET_MIME: PDF_MIME_TYPE,
    GOOGLE_SLIDE_MIME: PPTX_MIME_TYPE,
    GOOGLE_DRAWING_MIME: PDF_MIME_TYPE,
}

MIME_EXTENSION_OVERRIDES: dict[str, str] = {
    DOCX_MIME_TYPE: ".docx",
    PDF_MIME_TYPE: ".pdf",
    PPTX_MIME_TYPE: ".pptx",
}


@dataclass(frozen=True)
class _CredentialsConfig:
    credentials_json: str | None
    credentials_path: str | None
    impersonate_user: str | None


class GoogleDriveProvider:
    name = "google_drive"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._credentials = _CredentialsConfig(
            credentials_json=settings.sync_google_credentials_json,
            credentials_path=settings.sync_google_credentials_path,
            impersonate_user=settings.sync_google_impersonate_user,
        )
        self._service = self._build_service()

    # Start from the saved cursor, or ask Drive for a fresh starting point on first run.
    def ensure_cursor(self, cursor: str | None) -> str:
        if cursor and cursor.strip():
            return cursor.strip()

        request = self._service.changes().getStartPageToken(
            supportsAllDrives=self._settings.sync_google_include_shared_drives,
        )
        if self._settings.sync_google_shared_drive_id:
            request = self._service.changes().getStartPageToken(
                supportsAllDrives=True,
                driveId=self._settings.sync_google_shared_drive_id,
            )
        response = request.execute()
        token = str(response.get("startPageToken") or "").strip()
        if not token:
            raise RuntimeError("Unable to get Google Drive start page token")
        return token

    # Read one page of Drive change events and normalize them into source changes.
    def list_changes(self, *, cursor: str, batch_size: int) -> SourceChangeBatch:
        if not cursor.strip():
            raise ValueError("Google Drive cursor must be non-empty")

        query_kwargs: dict[str, Any] = {
            "pageToken": cursor,
            "pageSize": max(1, min(int(batch_size), 1000)),
            "includeRemoved": True,
            "supportsAllDrives": self._settings.sync_google_include_shared_drives,
            "includeItemsFromAllDrives": self._settings.sync_google_include_shared_drives,
            "fields": (
                "nextPageToken,newStartPageToken,"
                "changes(fileId,removed,time,"
                "file(id,name,mimeType,modifiedTime,md5Checksum,trashed,parents,webViewLink,version))"
            ),
        }
        if self._settings.sync_google_shared_drive_id:
            query_kwargs["driveId"] = self._settings.sync_google_shared_drive_id
            query_kwargs["corpora"] = "drive"

        response = self._service.changes().list(**query_kwargs).execute()
        raw_changes = response.get("changes") or []
        changes: list[SourceChange] = []
        for raw in raw_changes:
            change = self._to_change(raw)
            if change is None:
                continue
            changes.append(change)

        next_cursor = str(
            response.get("nextPageToken") or response.get("newStartPageToken") or cursor
        ).strip()
        if not next_cursor:
            next_cursor = cursor

        return SourceChangeBatch(cursor=next_cursor, changes=changes)

    # Download or export the latest file bytes and normalize them for the sync pipeline.
    def fetch_document(self, change: SourceChange) -> SourceDocument:
        file_payload = self._service.files().get(
            fileId=change.source_file_id,
            fields="id,name,mimeType,modifiedTime,md5Checksum,webViewLink,version",
            supportsAllDrives=self._settings.sync_google_include_shared_drives,
        ).execute()

        source_mime = str(file_payload.get("mimeType") or "").strip()
        file_name = str(file_payload.get("name") or change.source_path or change.source_file_id).strip()
        if not file_name:
            file_name = change.source_file_id

        content_bytes, parsed_mime, parsed_name = self._download_file(
            file_id=change.source_file_id,
            source_mime=source_mime,
            file_name=file_name,
        )

        content_hash = hashlib.sha256(content_bytes).hexdigest()
        revision_fingerprint = str(
            file_payload.get("md5Checksum")
            or file_payload.get("version")
            or file_payload.get("modifiedTime")
            or change.revision_fingerprint
        ).strip()

        metadata = {
            "google_drive_mime_type": source_mime,
            "google_drive_web_view_link": file_payload.get("webViewLink"),
            "google_drive_version": file_payload.get("version"),
        }
        return SourceDocument(
            provider=self.name,
            source_file_id=change.source_file_id,
            file_name=parsed_name,
            mime_type=parsed_mime,
            content_bytes=content_bytes,
            revision_fingerprint=revision_fingerprint,
            content_hash=content_hash,
            title=self._title_from_name(file_name),
            source_path=change.source_path or file_name,
            source_url=file_payload.get("webViewLink"),
            source_modified_at=file_payload.get("modifiedTime"),
            acl={},
            metadata=metadata,
        )

    # Decide whether a Drive event should be treated as an upsert or a delete.
    def _to_change(self, raw_change: dict[str, Any]) -> SourceChange | None:
        file_id = str(raw_change.get("fileId") or "").strip()
        if not file_id:
            return None
        removed = bool(raw_change.get("removed"))
        file_payload = raw_change.get("file") if isinstance(raw_change.get("file"), dict) else {}
        is_trashed = bool(file_payload.get("trashed"))
        parents = file_payload.get("parents") or []

        filtered_out_of_scope = False
        if self._settings.sync_google_folder_id and not removed and not is_trashed:
            filtered_out_of_scope = self._settings.sync_google_folder_id not in parents

        operation = "delete" if removed or is_trashed or filtered_out_of_scope else "upsert"
        revision_fingerprint = str(
            file_payload.get("md5Checksum")
            or file_payload.get("version")
            or file_payload.get("modifiedTime")
            or raw_change.get("time")
            or "0"
        ).strip()
        metadata = {
            "mime_type": file_payload.get("mimeType"),
            "modified_time": file_payload.get("modifiedTime"),
            "web_view_link": file_payload.get("webViewLink"),
            "version": file_payload.get("version"),
        }

        return SourceChange(
            provider=self.name,
            source_file_id=file_id,
            operation=operation,
            revision_fingerprint=revision_fingerprint or "0",
            content_hash=file_payload.get("md5Checksum"),
            source_path=file_payload.get("name"),
            metadata=metadata,
        )

    # Export native Google files into supported formats or download binary files as-is.
    def _download_file(
        self,
        *,
        file_id: str,
        source_mime: str,
        file_name: str,
    ) -> tuple[bytes, str, str]:
        from googleapiclient.http import MediaIoBaseDownload

        parsed_mime = source_mime
        parsed_name = file_name

        if source_mime.startswith("application/vnd.google-apps."):
            export_mime = GOOGLE_EXPORT_MIME_BY_SOURCE.get(source_mime)
            if not export_mime:
                raise RuntimeError(
                    f"Unsupported Google Workspace file type for MVP sync: {source_mime}"
                )
            request = self._service.files().export_media(
                fileId=file_id,
                mimeType=export_mime,
            )
            parsed_mime = export_mime
            parsed_name = self._with_extension(file_name, export_mime)
        else:
            request = self._service.files().get_media(
                fileId=file_id,
                supportsAllDrives=self._settings.sync_google_include_shared_drives,
            )

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue(), parsed_mime, parsed_name

    # Build the authenticated Drive client from service-account credentials.
    def _build_service(self):
        try:
            from google.oauth2 import service_account
            from googleapiclient.discovery import build
        except ImportError as exc:  # pragma: no cover - depends on runtime environment
            raise RuntimeError(
                "Google Drive sync requires google-api-python-client and google-auth dependencies."
            ) from exc

        scopes = [
            "https://www.googleapis.com/auth/drive.readonly",
        ]

        credentials = None
        if self._credentials.credentials_json and self._credentials.credentials_json.strip():
            info = json.loads(self._credentials.credentials_json)
            credentials = service_account.Credentials.from_service_account_info(
                info,
                scopes=scopes,
            )
        elif self._credentials.credentials_path and self._credentials.credentials_path.strip():
            credentials = service_account.Credentials.from_service_account_file(
                self._credentials.credentials_path,
                scopes=scopes,
            )
        else:
            raise RuntimeError(
                "Google Drive sync credentials are missing. Set "
                "DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_JSON or DOC_INGEST_SYNC_GOOGLE_CREDENTIALS_PATH."
            )

        if self._credentials.impersonate_user:
            credentials = credentials.with_subject(self._credentials.impersonate_user)

        return build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

    def _title_from_name(self, value: str) -> str:
        normalized = Path(value).stem.replace("_", " ").replace("-", " ").strip()
        return normalized or value

    def _with_extension(self, file_name: str, mime_type: str) -> str:
        extension = MIME_EXTENSION_OVERRIDES.get(mime_type)
        if not extension:
            return file_name
        if file_name.lower().endswith(extension):
            return file_name
        return f"{file_name}{extension}"
