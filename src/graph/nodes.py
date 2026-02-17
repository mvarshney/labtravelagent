"""Node wrapper functions for LangGraph."""

from __future__ import annotations

import json
import time
from typing import Any

from src.agents.base_agent import BaseAgent
from src.graph.graph_state import GraphState
from src.observability.trace import TraceEntry
from src.state.state_patch import apply_patch, validate_patch
from src.state.trip_state import TripState


def create_node_function(agent: BaseAgent):
    """Create a LangGraph-compatible node function from an agent.

    The returned function takes GraphState and returns updated GraphState.
    """

    def node_fn(state: GraphState) -> GraphState:
        trip_state_dict = state.get("trip_state", {})
        trip_state = TripState.model_validate(trip_state_dict)

        state_json = json.dumps(trip_state_dict, default=str)
        start = time.time()
        result = agent.run(state_json)
        latency_ms = (time.time() - start) * 1000

        # Validate patch
        valid, msg = validate_patch(trip_state, result.state_patch, agent.agent_type)
        if not valid:
            return {
                **state,
                "error": msg,
                "current_node": agent.agent_type,
                "previous_node": state.get("current_node", ""),
            }

        # Apply patch
        new_state = apply_patch(trip_state, result.state_patch)
        new_state_dict = new_state.model_dump(mode="json")

        # Build trace entry
        trace_entry = TraceEntry(
            node=agent.agent_type,
            prompt_version=agent.prompt_version,
            agent_type=agent.agent_type,
            state_patch=result.state_patch,
            tool_calls=result.tool_calls,
            next_edge=result.next_edge,
            confidence=result.confidence,
            latency_ms=latency_ms,
        ).model_dump()

        execution_trace = list(state.get("execution_trace", []))
        execution_trace.append(trace_entry)

        # For critic agents, store critic verdict in graph state
        critic_result = state.get("critic_result", {})
        if agent.agent_type == "critic_agent":
            critic_result = {
                "pass": not result.escalation,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
            }

        return {
            "trip_state": new_state_dict,
            "current_node": agent.agent_type,
            "previous_node": state.get("current_node", ""),
            "execution_trace": execution_trace,
            "critic_result": critic_result,
            "error": "",
            "done": False,
        }

    node_fn.__name__ = agent.agent_type
    return node_fn
