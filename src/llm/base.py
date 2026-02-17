"""LLM Provider protocol."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for LLM providers (structural typing)."""

    def invoke(
        self,
        system_prompt: str,
        user_message: str,
        agent_type: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Invoke the LLM and return a parsed JSON dict.

        Args:
            system_prompt: The system prompt for the agent.
            user_message: The user/state message to process.
            agent_type: Identifier for the agent (used by FakeLLM to pick canned response).
            temperature: LLM temperature parameter.

        Returns:
            Parsed JSON response as a dict.
        """
        ...
