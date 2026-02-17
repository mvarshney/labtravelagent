"""Simple diff reporter for regression comparison."""

from __future__ import annotations

from typing import Any


def format_comparison_report(comparison_result: dict[str, Any]) -> str:
    """Format a comparison result into a human-readable report."""
    lines = ["=== Regression Report ==="]

    if comparison_result.get("passed"):
        lines.append("Status: PASSED")
    else:
        lines.append("Status: FAILED")

    issues = comparison_result.get("issues", [])
    if issues:
        lines.append(f"\nIssues ({len(issues)}):")
        for issue in issues:
            lines.append(f"  - {issue}")

    metrics = comparison_result.get("metrics_diff", {})
    if metrics:
        lines.append("\nMetrics:")
        for key, val in metrics.items():
            lines.append(f"  {key}: {val}")

    return "\n".join(lines)
