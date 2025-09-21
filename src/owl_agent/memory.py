"""Lightweight in-memory store for agent narratives."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Deque, Iterable, List, Optional

from .schemas import AgentConfig, AgentMemoryEntry


class AgentMemoryStore:
    """Maintains a rolling buffer of memory entries with simple summarisation."""

    def __init__(self, config: Optional[AgentConfig] = None) -> None:
        self.config = config or AgentConfig()
        self._entries: Deque[AgentMemoryEntry] = deque(maxlen=self.config.max_memory_entries)
        self._chapters: List[AgentMemoryEntry] = []

    def add(self, entry: AgentMemoryEntry) -> None:
        """Append a new entry and collapse if required."""

        if entry.importance < 0:
            raise ValueError("importance must be non-negative")
        self._entries.append(entry)
        self._collapse_if_needed()

    def extend(self, entries: Iterable[AgentMemoryEntry]) -> None:
        for entry in entries:
            self.add(entry)

    def entries(self) -> List[AgentMemoryEntry]:
        """Return current memory entries in chronological order."""

        return list(self._chapters + list(self._entries))

    def recent_summary(self, limit: int = 3) -> str:
        """Create a short synopsis of the latest entries."""

        tail = list(self._entries)[-limit:]
        if not tail:
            return "No recent events recorded."
        formatted = [f"[{entry.timestamp.isoformat(timespec='seconds')}] {entry.summary}" for entry in tail]
        return " | ".join(formatted)

    def snapshot(self) -> List[AgentMemoryEntry]:
        """Return a shallow copy for persistence or debugging."""

        return self.entries()

    def _collapse_if_needed(self) -> None:
        if len(self._entries) < self.config.max_memory_entries:
            return
        midpoint = len(self._entries) // 2
        head = [self._entries.popleft() for _ in range(midpoint)]
        combined_summary = "; ".join(entry.summary for entry in head)
        combined_tags = sorted({tag for entry in head for tag in entry.tags})
        combined_events = sorted({event for entry in head for event in entry.related_events})
        collapsed_entry = AgentMemoryEntry(
            timestamp=datetime.utcnow(),
            summary=f"Chapter summary: {combined_summary}",
            related_events=combined_events,
            tags=combined_tags,
            importance=max(entry.importance for entry in head) if head else 0.5,
        )
        self._chapters.append(collapsed_entry)
        self._chapters = self._chapters[-self.config.max_memory_entries :]


__all__ = ["AgentMemoryStore"]
