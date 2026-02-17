"""Token usage and latency tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NodeMetrics:
    node: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0


class MetricsCollector:
    """Collects metrics across a graph execution."""

    def __init__(self):
        self._nodes: list[NodeMetrics] = []

    def record(self, metrics: NodeMetrics) -> None:
        self._nodes.append(metrics)

    def total_latency_ms(self) -> float:
        return sum(n.latency_ms for n in self._nodes)

    def total_tokens(self) -> int:
        return sum(n.total_tokens for n in self._nodes)

    def total_tool_calls(self) -> int:
        return sum(n.tool_calls for n in self._nodes)

    def summary(self) -> dict[str, Any]:
        return {
            "total_nodes": len(self._nodes),
            "total_latency_ms": self.total_latency_ms(),
            "total_tokens": self.total_tokens(),
            "total_tool_calls": self.total_tool_calls(),
            "per_node": [
                {
                    "node": n.node,
                    "latency_ms": n.latency_ms,
                    "tokens": n.total_tokens,
                    "tool_calls": n.tool_calls,
                }
                for n in self._nodes
            ],
        }
