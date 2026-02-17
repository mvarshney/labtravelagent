"""Attraction agent - suggests attractions at the destination."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class AttractionAgent(BaseAgent):
    """Suggests attractions and activities at the travel destination.

    Uses LLM to recommend attractions based on destination, dates,
    traveler preferences, and remaining budget after flights/hotel.
    """

    agent_type: str = "attraction_agent"
    prompt_file: str = "attraction_agent.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to suggest attractions."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)
        return result
