"""Tool registry: instantiates and provides access to all tools."""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool
from src.tools.flight_tools import BookFlightTool, SearchFlightsTool, VerifyFlightPriceTool
from src.tools.hotel_tools import BookHotelTool, SearchHotelsTool, VerifyHotelTool
from src.tools.payment_tools import ConfirmPaymentTool, CreatePaymentIntentTool


class ToolRegistry:
    """Registry that instantiates and holds all tools."""

    def __init__(self, mock: bool = True):
        self._tools: dict[str, BaseTool] = {}
        self._init_tools(mock)

    def _init_tools(self, mock: bool) -> None:
        tool_classes = [
            SearchFlightsTool,
            VerifyFlightPriceTool,
            BookFlightTool,
            SearchHotelsTool,
            VerifyHotelTool,
            BookHotelTool,
            CreatePaymentIntentTool,
            ConfirmPaymentTool,
        ]
        for cls in tool_classes:
            tool = cls(mock=mock)
            self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def get_all_call_logs(self) -> list[dict[str, Any]]:
        logs = []
        for tool in self._tools.values():
            logs.extend(tool.get_call_log())
        return logs

    def clear_all_logs(self) -> None:
        for tool in self._tools.values():
            tool.clear_log()
