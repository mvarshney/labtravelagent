"""Regression tests: compare current graph execution against baseline."""

import json
from datetime import date
from pathlib import Path

import pytest

from src.graph.builder import build_travel_graph
from src.graph.graph_state import GraphState
from src.llm.fake_provider import FakeLLMProvider
from src.replay.comparator import ReplayComparator
from src.state.trip_state import TravelDates, Traveler, TripState
from src.tools.registry import ToolRegistry
from tests.regression.reporter import format_comparison_report

BASELINES_DIR = Path(__file__).parent / "baselines"


@pytest.fixture
def current_trace():
    """Run graph and return execution trace."""
    llm = FakeLLMProvider()
    tools = ToolRegistry(mock=True)
    graph = build_travel_graph(llm, tools)
    state = TripState(
        session_id="regression-test",
        user_id="user-reg",
        destination="Paris",
        dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
        travelers=[Traveler(name="Alice", age=30)],
        budget=3000.0,
    )
    initial: GraphState = {
        "trip_state": state.model_dump(mode="json"),
        "current_node": "",
        "previous_node": "",
        "execution_trace": [],
        "critic_result": {},
        "error": "",
        "done": False,
    }
    result = graph.invoke(initial)
    return {
        "session_id": "regression-test",
        "entries": result["execution_trace"],
    }


@pytest.fixture
def baseline():
    with open(BASELINES_DIR / "golden_baseline.json") as f:
        return json.load(f)


def test_node_sequence_matches_baseline(current_trace, baseline):
    """Current execution should follow the same node sequence as baseline."""
    current_nodes = [e["node"] for e in current_trace["entries"]]
    expected_nodes = baseline["expected_node_sequence"]
    assert current_nodes == expected_nodes, (
        f"Node sequence changed:\n  Expected: {expected_nodes}\n  Got: {current_nodes}"
    )


def test_tool_call_count_stable(current_trace, baseline):
    """Tool call count should not increase significantly."""
    comparator = ReplayComparator()
    result = comparator.compare(baseline, current_trace)
    report = format_comparison_report({
        "passed": result.passed,
        "issues": result.issues,
        "metrics_diff": result.metrics_diff,
    })
    # Allow some variance but flag large changes
    current_tools = sum(len(e.get("tool_calls", [])) for e in current_trace["entries"])
    baseline_tools = sum(len(e.get("tool_calls", [])) for e in baseline["entries"])
    assert current_tools <= baseline_tools * 2, (
        f"Tool calls increased too much: {baseline_tools} -> {current_tools}\n{report}"
    )


def test_no_new_unexpected_nodes(current_trace, baseline):
    """No unexpected new nodes should appear in the trace."""
    expected_nodes = set(baseline["expected_node_sequence"])
    current_nodes = set(e["node"] for e in current_trace["entries"])
    unexpected = current_nodes - expected_nodes
    assert not unexpected, f"Unexpected nodes in execution: {unexpected}"


def test_completion_rate(current_trace):
    """Graph should complete successfully (reach booking_finalizer)."""
    nodes = [e["node"] for e in current_trace["entries"]]
    assert "booking_finalizer" in nodes, "Graph did not reach booking finalization"
