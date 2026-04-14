from __future__ import annotations

import unittest

from document_ingestion.sources.base import SourceChange
from document_ingestion.sync import coalesce_changes


class SyncCoalesceTests(unittest.TestCase):
    def test_keeps_latest_change_per_file(self) -> None:
        changes = [
            SourceChange(
                provider="google_drive",
                source_file_id="file-1",
                operation="upsert",
                revision_fingerprint="rev-1",
            ),
            SourceChange(
                provider="google_drive",
                source_file_id="file-2",
                operation="upsert",
                revision_fingerprint="rev-1",
            ),
            SourceChange(
                provider="google_drive",
                source_file_id="file-1",
                operation="delete",
                revision_fingerprint="rev-2",
            ),
        ]

        coalesced = coalesce_changes(changes)
        by_file = {item.source_file_id: item for item in coalesced}

        self.assertEqual(len(coalesced), 2)
        self.assertEqual(by_file["file-1"].operation, "delete")
        self.assertEqual(by_file["file-1"].revision_fingerprint, "rev-2")


if __name__ == "__main__":
    unittest.main()
