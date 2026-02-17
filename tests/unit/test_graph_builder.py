"""Tests for the LangGraph travel booking graph integration."""

from __future__ import annotations

import json
from datetime import date

import pytest

from src.graph.builder import build_travel_graph
from src.graph.graph_state import GraphState
from src.llm.fake_provider import FakeLLMProvider
from src.state.trip_state import TravelDates, Traveler, TripState
from src.tools.registry import ToolRegistry


def _make_initial_state(trip_state: TripState) -> GraphState:
    """Build the initial GraphState dict from a TripState."""
    return {
        "trip_state": trip_state.model_dump(mode="json"),
        "current_node": "",
        "previous_node": "",
        "execution_trace": [],
        "critic_result": {},
        "error": "",
        "done": False,
    }


@pytest.fixture
def sample_trip() -> TripState:
    """A minimal trip state suitable for end-to-end graph execution."""
    return TripState(
        session_id="test-graph-session",
        user_id="user-42",
        destination="Paris",
        dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
        travelers=[Traveler(name="Alice", age=30)],
        budget=5000.0,
        constraints={"direct_flights_only": True},
    )


# ---- Test 1: Graph compiles without error ----

def test_graph_compiles(fake_llm: FakeLLMProvider, mock_tools: ToolRegistry):
    """build_travel_graph should return a compiled graph object without raising."""
    graph = build_travel_graph(fake_llm, mock_tools)
    assert graph is not None


# ---- Test 2: End-to-end invocation produces booking data ----

def test_graph_end_to_end(
    fake_llm: FakeLLMProvider,
    mock_tools: ToolRegistry,
    sample_trip: TripState,
):
    """Invoking the full graph should return a result containing trip_state
    with booking-related data populated."""
    graph = build_travel_graph(fake_llm, mock_tools)
    initial_state = _make_initial_state(sample_trip)

    result = graph.invoke(initial_state)

    assert result is not None
    assert "trip_state" in result

    trip = result["trip_state"]
    # The graph should have progressed the flight and hotel beyond PENDING
    assert trip.get("flight") is not None
    assert trip.get("hotel") is not None
    # At minimum, flight options should have been populated by the search agent
    flight = trip["flight"]
    assert (
        flight.get("booking_status") != "pending"
        or flight.get("options")
        or flight.get("booking_id")
    ), "Flight state should have progressed beyond initial pending state"


# ---- Test 3: Execution trace is populated ----

def test_graph_execution_trace_populated(
    fake_llm: FakeLLMProvider,
    mock_tools: ToolRegistry,
    sample_trip: TripState,
):
    """After a full graph run the execution_trace list must be non-empty."""
    graph = build_travel_graph(fake_llm, mock_tools)
    initial_state = _make_initial_state(sample_trip)

    result = graph.invoke(initial_state)

    trace = result.get("execution_trace", [])
    assert len(trace) > 0, "execution_trace should contain at least one entry"
    # Each trace entry should record the node that produced it
    for entry in trace:
        assert "node" in entry, "Each trace entry must include a 'node' key"


# ---- Test 4: Graph passes through all expected nodes ----

def test_graph_passes_through_all_nodes(
    fake_llm: FakeLLMProvider,
    mock_tools: ToolRegistry,
    sample_trip: TripState,
):
    """The execution trace should contain the expected sequence of core nodes
    in the happy-path flow."""
    graph = build_travel_graph(fake_llm, mock_tools)
    initial_state = _make_initial_state(sample_trip)

    result = graph.invoke(initial_state)

    trace = result.get("execution_trace", [])
    visited_nodes = [entry["node"] for entry in trace]

    # The happy-path node sequence defined in the graph builder
    expected_nodes = [
        "intent_normalizer",
        "feasibility_analyzer",
        "flight_search_agent",
        "critic_agent",          # critic_flight node uses CriticAgent
        "flight_selector",
        "hotel_search_agent",
        "hotel_selector",
        "attraction_agent",
        "itinerary_synthesizer",
        "pre_booking_verifier",
        "critic_agent",          # critic_pre_booking
        "payment_executor",
        "booking_finalizer",
        "critic_agent",          # critic_final
    ]

    for node in expected_nodes:
        assert node in visited_nodes, (
            f"Expected node '{node}' in execution trace but it was not found. "
            f"Visited: {visited_nodes}"
        )


# ---- Test 5: Final state has flight and hotel booking IDs ----

def test_graph_final_state_has_bookings(
    fake_llm: FakeLLMProvider,
    mock_tools: ToolRegistry,
    sample_trip: TripState,
):
    """After a complete graph run the final trip_state should contain
    booking IDs for both flight and hotel."""
    graph = build_travel_graph(fake_llm, mock_tools)
    initial_state = _make_initial_state(sample_trip)

    result = graph.invoke(initial_state)

    trip = result["trip_state"]

    flight = trip.get("flight", {})
    hotel = trip.get("hotel", {})

    # The booking_finalizer fake response sets booking references
    flight_has_booking = (
        flight.get("booking_id") is not None
        or flight.get("booking_reference") is not None
    )
    hotel_has_booking = (
        hotel.get("booking_id") is not None
        or hotel.get("booking_reference") is not None
    )

    assert flight_has_booking, (
        f"Flight should have a booking ID or reference after full graph run. "
        f"Flight state: {json.dumps(flight, default=str)}"
    )
    assert hotel_has_booking, (
        f"Hotel should have a booking ID or reference after full graph run. "
        f"Hotel state: {json.dumps(hotel, default=str)}"
    )
