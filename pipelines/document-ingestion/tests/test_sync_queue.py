from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from document_ingestion.queue import NewQueueTask, QueueTaskPayload, SqliteTaskQueue


class SyncQueueTests(unittest.TestCase):
    def test_enqueue_dedupes_by_op_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            queue = SqliteTaskQueue(str(Path(tmp_dir) / "sync.db"))

            task = NewQueueTask(
                op_key="same-op-key",
                provider="google_drive",
                source_file_id="file-1",
                operation="upsert",
                revision_fingerprint="rev-1",
                payload=QueueTaskPayload(source_path="doc.pdf", content_hash="abc"),
            )
            created = queue.enqueue_many([task, task])
            self.assertEqual(created, 1)

            claimed = queue.claim_ready(limit=10, lease_seconds=60)
            self.assertEqual(len(claimed), 1)
            self.assertEqual(claimed[0].op_key, "same-op-key")

    def test_failed_task_moves_to_terminal_failed_when_retries_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            queue = SqliteTaskQueue(str(Path(tmp_dir) / "sync.db"))
            queue.enqueue_many(
                [
                    NewQueueTask(
                        op_key="op-1",
                        provider="google_drive",
                        source_file_id="file-1",
                        operation="upsert",
                        revision_fingerprint="rev-1",
                        payload=QueueTaskPayload(),
                    )
                ]
            )

            claimed = queue.claim_ready(limit=1, lease_seconds=60)
            self.assertEqual(len(claimed), 1)
            queue.mark_failed(
                task_id=claimed[0].id,
                error="boom",
                max_retries=0,
                retry_base_seconds=1,
            )

            claimed_after_failure = queue.claim_ready(limit=1, lease_seconds=60)
            self.assertEqual(claimed_after_failure, [])


if __name__ == "__main__":
    unittest.main()
