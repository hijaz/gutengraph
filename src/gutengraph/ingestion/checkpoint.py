from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class Checkpoint:
    """
    JSON-backed progress tracker for resumable multi-day ingestion runs.

    Tracks completed book IDs for a named pass (e.g. "embeddings" or
    "extraction"). On restart, already-completed books are skipped.

    File writes are atomic: data is written to a .tmp file then renamed,
    so a crash mid-write never corrupts the checkpoint.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._completed: set[int] = set()
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            data = json.loads(self._path.read_text())
            self._completed = set(data.get("completed_ids", []))
            logger.info(
                "Checkpoint %s — resuming after %d completed books",
                self._path.name,
                len(self._completed),
            )
        else:
            logger.info("No checkpoint at %s — starting fresh", self._path)

    def is_done(self, book_id: int) -> bool:
        return book_id in self._completed

    def mark_done(self, book_id: int) -> None:
        self._completed.add(book_id)
        self._save()

    def mark_batch_done(self, book_ids: list[int]) -> None:
        """Mark multiple books complete in a single atomic write."""
        self._completed.update(book_ids)
        self._save()

    def completed_count(self) -> int:
        return len(self._completed)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"completed_ids": sorted(self._completed)}, indent=2)
        )
        os.replace(tmp, self._path)  # atomic rename — safe across all POSIX systems
