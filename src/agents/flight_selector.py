"""Flight selector agent - picks the best flight from options."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class FlightSelectorAgent(BaseAgent):
    """Selects the best flight from available options.

    Uses LLM to evaluate flight options against user preferences
    and constraints. Sets flight.selected_option on state.
    """

    agent_type: str = "flight_selector"
    prompt_file: str = "flight_selector.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to select best flight from options."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        result.state_patch.setdefault("flight", {})
        if "flight" in result.state_patch:
            result.state_patch["flight"]["booking_status"] = "selected"

        return result
