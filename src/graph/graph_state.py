"""Graph state TypedDict wrapping TripState for LangGraph."""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    """LangGraph state dict. trip_state is serialized TripState dict."""
    trip_state: dict[str, Any]
    current_node: str
    previous_node: str
    execution_trace: list[dict[str, Any]]
    critic_result: dict[str, Any]
    error: str
    done: bool
