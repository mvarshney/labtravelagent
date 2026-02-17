"""Execution trace recorder for replayable traces."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TraceEntry(BaseModel):
    node: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    prompt_version: str = ""
    agent_type: str = ""
    state_before: dict[str, Any] = Field(default_factory=dict)
    state_after: dict[str, Any] = Field(default_factory=dict)
    state_patch: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    llm_response: dict[str, Any] = Field(default_factory=dict)
    next_edge: str = ""
    confidence: float = 0.0
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None


class ExecutionTrace:
    """Collects trace entries for a full graph execution."""

    def __init__(self, session_id: str = ""):
        self.session_id = session_id
        self.entries: list[TraceEntry] = []
        self.start_time = datetime.utcnow().isoformat()

    def add_entry(self, entry: TraceEntry) -> None:
        self.entries.append(entry)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "start_time": self.start_time,
            "entries": [e.model_dump() for e in self.entries],
            "total_entries": len(self.entries),
        }

    @property
    def last_entry(self) -> TraceEntry | None:
        return self.entries[-1] if self.entries else None
