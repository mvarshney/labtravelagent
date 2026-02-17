"""Hotel search agent - searches for available hotels."""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class HotelSearchAgent(BaseAgent):
    """Searches for hotels matching the trip requirements.

    Calls the search_hotels tool, then passes results to the LLM
    for ranking and filtering. Sets hotel.options on state.
    """

    agent_type: str = "hotel_search_agent"
    prompt_file: str = "hotel_search_agent.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Search hotels via tool, then have LLM rank results."""
        state: dict[str, Any] = json.loads(state_json)

        tool_result = self.call_tool(
            "search_hotels",
            destination=state.get("destination", ""),
            check_in=state.get("dates", {}).get("start", ""),
            check_out=state.get("dates", {}).get("end", ""),
            guests=len(state.get("travelers", [1])),
        )

        augmented_message = json.dumps({
            "trip_state": state,
            "hotel_search_results": tool_result,
        })

        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=augmented_message,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        result.state_patch.setdefault("hotel", {})
        result.state_patch["hotel"]["options"] = tool_result.get("hotels", [])
        result.state_patch["hotel"]["booking_status"] = "options_found"
        result.tool_calls = [{"tool": "search_hotels", "result": tool_result}]

        return result
