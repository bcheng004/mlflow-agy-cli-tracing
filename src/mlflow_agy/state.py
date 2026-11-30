"""Incremental per-conversation checkpointing with file locking."""

from __future__ import annotations

import contextlib
import fcntl
import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlflow_agy.config import get_state_dir


class ConversationStateStore:
    """Stores the last traced ``step_index`` per conversation to avoid duplicates."""

    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = state_dir or get_state_dir()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "state.json"

    @contextlib.contextmanager
    def lock(self, conversation_id: str) -> Iterator[None]:
        """Acquire an exclusive per-conversation advisory lock."""
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in conversation_id)
        lock_path = self.state_dir / f".lock-{safe_id}"
        with open(lock_path, "w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {}
        try:
            with open(self.state_file, encoding="utf-8") as fh:
                data = json.load(fh)
                return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        tmp_path = self.state_file.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        tmp_path.replace(self.state_file)

    def get_last_step_index(self, conversation_id: str) -> int:
        data = self._load()
        entry = data.get(conversation_id)
        if isinstance(entry, dict) and isinstance(entry.get("last_step_index"), int):
            return entry["last_step_index"]
        return -1

    def update_checkpoint(
        self,
        conversation_id: str,
        last_step_index: int,
        trace_ids: list[str] | None = None,
    ) -> None:
        data = self._load()
        existing = data.get(conversation_id)
        if not isinstance(existing, dict):
            existing = {}

        prev_traces = existing.get("trace_ids")
        merged_traces = list(prev_traces) if isinstance(prev_traces, list) else []
        if trace_ids:
            merged_traces.extend(trace_ids)

        data[conversation_id] = {
            "last_step_index": max(int(existing.get("last_step_index", -1)), last_step_index),
            "trace_ids": merged_traces[-100:],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save(data)

    def reset_conversation(self, conversation_id: str) -> None:
        data = self._load()
        if conversation_id in data:
            del data[conversation_id]
            self._save(data)
