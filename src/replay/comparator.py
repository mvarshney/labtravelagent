"""Compare replay results vs baseline for regression testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ComparisonResult:
    passed: bool = True
    issues: list[str] = field(default_factory=list)
    metrics_diff: dict[str, Any] = field(default_factory=dict)


class ReplayComparator:
    """Compare two execution traces for regression detection."""

    def compare(
        self,
        baseline: dict[str, Any],
        current: dict[str, Any],
    ) -> ComparisonResult:
        result = ComparisonResult()

        b_entries = baseline.get("entries", [])
        c_entries = current.get("entries", [])

        if len(b_entries) != len(c_entries):
            result.issues.append(
                f"Node count changed: {len(b_entries)} -> {len(c_entries)}"
            )

        b_nodes = [e["node"] for e in b_entries]
        c_nodes = [e["node"] for e in c_entries]
        if b_nodes != c_nodes:
            result.issues.append(f"Node sequence changed: {b_nodes} -> {c_nodes}")

        b_tools = sum(len(e.get("tool_calls", [])) for e in b_entries)
        c_tools = sum(len(e.get("tool_calls", [])) for e in c_entries)
        if c_tools > b_tools * 1.5:
            result.issues.append(
                f"Tool call count increased significantly: {b_tools} -> {c_tools}"
            )

        result.metrics_diff = {
            "node_count": {"baseline": len(b_entries), "current": len(c_entries)},
            "tool_calls": {"baseline": b_tools, "current": c_tools},
        }

        result.passed = len(result.issues) == 0
        return result
