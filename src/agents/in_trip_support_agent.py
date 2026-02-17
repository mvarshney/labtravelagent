"""In-trip support agent - handles issues during the trip."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class InTripSupportAgent(BaseAgent):
    """Provides support for in-trip issues like cancellations and changes.

    Uses LLM to understand the traveler's issue, consult policies,
    and recommend next steps. May route to PolicyRetrieverAgent.
    """

    agent_type: str = "in_trip_support_agent"
    prompt_file: str = "in_trip_support_agent.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to handle in-trip support request."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)
        return result
