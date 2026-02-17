"""Feasibility analyzer agent - checks if the trip request is viable."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class FeasibilityAnalyzerAgent(BaseAgent):
    """Analyzes whether the requested trip is feasible given constraints.

    Checks budget, date availability, destination validity, and traveler
    requirements. Escalates if confidence is too low.
    """

    agent_type: str = "feasibility_analyzer"
    prompt_file: str = "feasibility_analyzer.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to analyze feasibility. Escalate if confidence < 0.3."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)

        if result.confidence < 0.3:
            result.escalation = True
            result.next_edge = "human_escalation"
            result.reasoning = (
                result.reasoning or "Low confidence in feasibility analysis."
            )

        return result
