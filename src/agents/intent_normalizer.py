"""Intent normalizer agent - parses raw user input into structured intent."""

from __future__ import annotations

from src.agents.base_agent import AgentResult, BaseAgent


class IntentNormalizerAgent(BaseAgent):
    """Normalizes raw user input into structured travel intent.

    Extracts destination, dates, travelers, budget, and constraints
    from free-form user messages. No tools required.
    """

    agent_type: str = "intent_normalizer"
    prompt_file: str = "intent_normalizer.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to normalize user intent. No tool calls needed."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        result = self._parse_response(raw)
        result.tool_calls = []
        return result
