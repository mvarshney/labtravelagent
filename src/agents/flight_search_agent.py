"""Flight search agent - searches for available flights."""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class FlightSearchAgent(BaseAgent):
    """Searches for flights matching the trip requirements.

    Calls the search_flights tool, then passes results to the LLM
    for ranking and filtering. Sets flight.options on state.
    """

    agent_type: str = "flight_search_agent"
    prompt_file: str = "flight_search_agent.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Search flights via tool, then have LLM rank results."""
        state: dict[str, Any] = json.loads(state_json)

        tool_result = self.call_tool(
            "search_flights",
            origin=state.get("origin", ""),
            destination=state.get("destination", ""),
            departure_date=state.get("dates", {}).get("start", ""),
            return_date=state.get("dates", {}).get("end", ""),
            travelers=len(state.get("travelers", [1])),
        )

        augmented_message = json.dumps({
            "trip_state": state,
            "flight_search_results": tool_result,
        })

        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=augmented_message,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        result.state_patch.setdefault("flight", {})
        result.state_patch["flight"]["options"] = tool_result.get("flights", [])
        result.state_patch["flight"]["booking_status"] = "options_found"
        result.tool_calls = [{"tool": "search_flights", "result": tool_result}]

        return result
