"""Critic agent - validates agent outputs and state transitions."""

from __future__ import annotations

from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class CriticAgent(BaseAgent):
    """Reviews agent outputs for correctness and safety.

    Evaluates prompt traces, tool calls, and state diffs. Returns
    pass/fail with risk_score and reasoning. On failure, reroutes
    the graph to the offending node.
    """

    agent_type: str = "critic_agent"
    prompt_file: str = "critic_agent.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Call LLM to critique the last agent's output."""
        raw: dict[str, Any] = self.llm.invoke(
            system_prompt=self.system_prompt,
            user_message=state_json,
            agent_type=self.agent_type,
        )

        verdict = raw.get("verdict", raw.get("state_patch", {}).get("pass", True))
        if isinstance(verdict, bool):
            verdict = "pass" if verdict else "fail"
        risk_score = raw.get("risk_score", 0.0)
        reasoning_summary = raw.get("reasoning_summary", "")

        # Critic does not modify TripState fields, only sets escalation on failure
        state_patch: dict[str, Any] = {}
        escalation = False
        next_edge = "continue"

        if verdict == "fail":
            escalation = True
            state_patch["escalation"] = True
            rerun_node = raw.get("rerun_node", "")
            if rerun_node:
                next_edge = rerun_node

        return AgentResult(
            state_patch=state_patch,
            next_edge=next_edge,
            confidence=1.0 - risk_score,
            escalation=escalation,
            reasoning=f"Critic {verdict} (risk={risk_score}): {reasoning_summary}",
        )
