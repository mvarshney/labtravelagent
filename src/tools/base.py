"""Base tool with mock/real routing and call logging."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ToolCall(BaseModel):
    """Record of a tool invocation."""
    tool_name: str
    timestamp: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    mock: bool
    duration_ms: float = 0.0


class BaseTool(ABC):
    """Abstract base tool with mock toggle, call logging, and schema validation."""

    def __init__(self, mock: bool = True):
        self.mock = mock
        self.call_log: list[ToolCall] = []

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        """Execute in mock mode with deterministic responses."""
        ...

    @abstractmethod
    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        """Execute against real APIs."""
        ...

    def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the tool, routing to mock or real implementation."""
        start = datetime.utcnow()

        if self.mock:
            result = self._execute_mock(**kwargs)
        else:
            result = self._execute_real(**kwargs)

        elapsed = (datetime.utcnow() - start).total_seconds() * 1000

        call = ToolCall(
            tool_name=self.name,
            timestamp=start.isoformat(),
            inputs=kwargs,
            outputs=result,
            mock=self.mock,
            duration_ms=elapsed,
        )
        self.call_log.append(call)
        logger.info("Tool call: %s mock=%s", self.name, self.mock)

        return result

    def get_call_log(self) -> list[dict[str, Any]]:
        return [c.model_dump() for c in self.call_log]

    def clear_log(self) -> None:
        self.call_log.clear()
