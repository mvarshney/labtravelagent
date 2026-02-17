"""Base agent with prompt loading, LLM calling, and structured output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.llm.base import LLMProvider
from src.tools.registry import ToolRegistry

PROMPTS_DIR = Path(__file__).parent / "prompts"


class AgentResult(BaseModel):
    """Standardized agent output."""
    state_patch: dict[str, Any] = Field(default_factory=dict)
    next_edge: str = "continue"
    confidence: float = 0.5
    escalation: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    reasoning: str = ""


class BaseAgent:
    """Base class for all LLM-powered agents."""

    agent_type: str = ""
    prompt_file: str = ""
    prompt_version: str = "1.0"

    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry | None = None,
    ):
        self.llm = llm
        self.tool_registry = tool_registry
        self._system_prompt: str | None = None

    @property
    def system_prompt(self) -> str:
        if self._system_prompt is None:
            self._system_prompt = self._load_prompt()
        return self._system_prompt

    def _load_prompt(self) -> str:
        path = PROMPTS_DIR / self.prompt_file
        if path.exists():
            return path.read_text()
        return f"You are the {self.agent_type} agent. Respond with valid JSON only."

    def run(self, state_json: str) -> AgentResult:
        """Execute the agent: call LLM and parse response."""
        raw = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )
        return self._parse_response(raw)

    def _parse_response(self, raw: dict[str, Any]) -> AgentResult:
        return AgentResult(
            state_patch=raw.get("state_patch", {}),
            next_edge=raw.get("next_edge", "continue"),
            confidence=raw.get("confidence", 0.5),
            escalation=raw.get("escalation", False),
            tool_calls=raw.get("tool_calls", []),
            reasoning=raw.get("reasoning", ""),
        )

    def call_tool(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        """Helper to call a tool via the registry."""
        if self.tool_registry is None:
            raise RuntimeError(f"Agent {self.agent_type} has no tool registry")
        return self.tool_registry.get(tool_name).execute(**kwargs)
