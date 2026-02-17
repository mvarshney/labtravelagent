"""Itinerary synthesizer agent - creates a complete trip summary."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class ItinerarySynthesizerAgent(BaseAgent):
    """Synthesizes all booking components into a coherent itinerary.

    Combines flight, hotel, and attraction data into a structured
    itinerary_summary string for the traveler.
    """

    agent_type: str = "itinerary_synthesizer"
    prompt_file: str = "itinerary_synthesizer.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to create itinerary summary."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        if "itinerary_summary" not in result.state_patch:
            result.state_patch["itinerary_summary"] = result.reasoning

        return result
