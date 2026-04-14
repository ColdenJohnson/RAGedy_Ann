from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from document_ingestion.state import SyncStateStore


class SyncStateStoreTests(unittest.TestCase):
    def test_cursor_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SyncStateStore(str(Path(tmp_dir) / "sync.db"))
            self.assertIsNone(store.get_cursor("google_drive"))

            store.set_cursor("google_drive", "cursor-1")
            self.assertEqual(store.get_cursor("google_drive"), "cursor-1")

    def test_file_state_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SyncStateStore(str(Path(tmp_dir) / "sync.db"))
            store.upsert_file_state(
                provider="google_drive",
                source_file_id="file-1",
                revision_fingerprint="rev-1",
                content_hash="hash-1",
                source_path="folder/doc.pdf",
                tombstoned=False,
            )

            state = store.get_file_state("google_drive", "file-1")
            self.assertIsNotNone(state)
            assert state is not None
            self.assertEqual(state.last_revision_fingerprint, "rev-1")
            self.assertEqual(state.last_content_hash, "hash-1")
            self.assertFalse(state.tombstoned)
            self.assertIsNotNone(state.last_success_at)
            self.assertIsNone(state.last_error_at)

    def test_error_state_records_last_error_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SyncStateStore(str(Path(tmp_dir) / "sync.db"))
            store.upsert_file_state(
                provider="google_drive",
                source_file_id="file-1",
                revision_fingerprint="rev-1",
                content_hash="hash-1",
                source_path="folder/doc.pdf",
                tombstoned=False,
            )
            state_after_success = store.get_file_state("google_drive", "file-1")
            assert state_after_success is not None
            self.assertIsNotNone(state_after_success.last_success_at)
            self.assertIsNone(state_after_success.last_error_at)

            store.upsert_file_state(
                provider="google_drive",
                source_file_id="file-1",
                revision_fingerprint="rev-1",
                content_hash="hash-1",
                source_path="folder/doc.pdf",
                tombstoned=False,
                error="boom",
            )
            state_after_error = store.get_file_state("google_drive", "file-1")
            assert state_after_error is not None
            self.assertEqual(state_after_error.last_error, "boom")
            self.assertIsNotNone(state_after_error.last_success_at)
            self.assertIsNotNone(state_after_error.last_error_at)


if __name__ == "__main__":
    unittest.main()
