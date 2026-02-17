"""Hotel selector agent - picks the best hotel from options."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class HotelSelectorAgent(BaseAgent):
    """Selects the best hotel from available options.

    Uses LLM to evaluate hotel options against user preferences
    and constraints. Sets hotel.selected_option on state.
    """

    agent_type: str = "hotel_selector"
    prompt_file: str = "hotel_selector.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to select best hotel from options."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        result.state_patch.setdefault("hotel", {})
        if "hotel" in result.state_patch:
            result.state_patch["hotel"]["booking_status"] = "selected"

        return result
