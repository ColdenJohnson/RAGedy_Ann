from __future__ import annotations

import unittest
from types import SimpleNamespace

from document_ingestion.sources.google_drive import GoogleDriveProvider


class GoogleDriveProviderChangeTests(unittest.TestCase):
    def test_folder_filtered_change_out_of_scope_becomes_delete(self) -> None:
        provider = GoogleDriveProvider.__new__(GoogleDriveProvider)
        provider._settings = SimpleNamespace(sync_google_folder_id="folder-1")

        change = provider._to_change(
            {
                "fileId": "file-1",
                "removed": False,
                "file": {
                    "name": "doc",
                    "mimeType": "application/pdf",
                    "parents": ["folder-2"],
                    "version": "3",
                    "modifiedTime": "2026-04-04T00:00:00Z",
                },
            }
        )

        self.assertIsNotNone(change)
        assert change is not None
        self.assertEqual(change.operation, "delete")

    def test_folder_filtered_change_in_scope_is_upsert(self) -> None:
        provider = GoogleDriveProvider.__new__(GoogleDriveProvider)
        provider._settings = SimpleNamespace(sync_google_folder_id="folder-1")

        change = provider._to_change(
            {
                "fileId": "file-1",
                "removed": False,
                "file": {
                    "name": "doc",
                    "mimeType": "application/pdf",
                    "parents": ["folder-1"],
                    "version": "4",
                    "modifiedTime": "2026-04-04T00:00:00Z",
                },
            }
        )

        self.assertIsNotNone(change)
        assert change is not None
        self.assertEqual(change.operation, "upsert")


if __name__ == "__main__":
    unittest.main()
