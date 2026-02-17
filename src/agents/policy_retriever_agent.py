"""Policy retriever agent - RAG-backed policy lookup."""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent
from src.rag.retriever import PolicyRetriever


class PolicyRetrieverAgent(BaseAgent):
    """Retrieves relevant airline policies using RAG.

    Does not mutate TripState. Returns policy passages and citations
    in the reasoning field for use by InTripSupportAgent.
    """

    agent_type: str = "policy_retriever_agent"
    prompt_file: str = "policy_retriever_agent.txt"
    prompt_version: str = "1.0"

    def __init__(self, llm, policy_retriever: PolicyRetriever | None = None, **kwargs):
        super().__init__(llm, **kwargs)
        self.policy_retriever = policy_retriever

    def run(self, state_json: str) -> AgentResult:
        """Retrieve relevant policies for the query in state."""
        state: dict[str, Any] = json.loads(state_json)
        query = state.get("error", "") or state.get("itinerary_summary", "")

        if not self.policy_retriever or not query:
            return AgentResult(
                state_patch={},
                next_edge="continue",
                confidence=0.5,
                reasoning="no policy found",
            )

        result = self.policy_retriever.retrieve(query)

        if not result.found:
            return AgentResult(
                state_patch={},
                next_edge="continue",
                confidence=0.5,
                reasoning="no policy found",
            )

        passages_text = "\n---\n".join(
            p["text"] for p in result.passages
        )
        citations = ", ".join(result.citations)

        return AgentResult(
            state_patch={},
            next_edge="continue",
            confidence=0.9,
            reasoning=f"Policy found:\n{passages_text}\n\nCitations: {citations}",
        )
