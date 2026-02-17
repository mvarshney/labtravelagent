"""Deterministic fake LLM provider for testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


FAKE_RESPONSES_DIR = Path(__file__).parent / "fake_responses"


class FakeLLMProvider:
    """Returns canned JSON responses based on agent_type.

    Loads from fake_responses/<agent_type>.json. Supports scenario overrides
    and tracks call counts per agent_type.
    """

    def __init__(
        self,
        responses_dir: Path | None = None,
        scenario_overrides: dict[str, dict[str, Any]] | None = None,
    ):
        self._responses_dir = responses_dir or FAKE_RESPONSES_DIR
        self._scenario_overrides = scenario_overrides or {}
        self._call_counts: dict[str, int] = {}
        self._response_cache: dict[str, dict[str, Any]] = {}

    @property
    def call_counts(self) -> dict[str, int]:
        return dict(self._call_counts)

    def invoke(
        self,
        system_prompt: str,
        user_message: str,
        agent_type: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self._call_counts[agent_type] = self._call_counts.get(agent_type, 0) + 1

        if agent_type in self._scenario_overrides:
            return self._scenario_overrides[agent_type]

        if agent_type not in self._response_cache:
            self._response_cache[agent_type] = self._load_response(agent_type)

        return self._response_cache[agent_type]

    def _load_response(self, agent_type: str) -> dict[str, Any]:
        path = self._responses_dir / f"{agent_type}.json"
        if not path.exists():
            return {
                "state_patch": {},
                "next_edge": "continue",
                "confidence": 0.5,
                "escalation": False,
            }
        with open(path) as f:
            return json.load(f)

    def reset(self) -> None:
        self._call_counts.clear()
        self._response_cache.clear()
