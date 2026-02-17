"""Record execution traces to JSON files for replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.observability.trace import ExecutionTrace


class TraceRecorder:
    """Records execution traces to JSON files."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, trace: ExecutionTrace, filename: str | None = None) -> Path:
        """Save a trace to a JSON file."""
        if filename is None:
            filename = f"trace_{trace.session_id}.json"
        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump(trace.to_dict(), f, indent=2, default=str)
        return path

    def load(self, path: Path) -> dict[str, Any]:
        """Load a trace from a JSON file."""
        with open(path) as f:
            return json.load(f)
