"""Invariant tests: system-wide correctness rules that must always hold."""

import json
from datetime import date

import pytest

from src.graph.builder import build_travel_graph
from src.graph.graph_state import GraphState
from src.llm.fake_provider import FakeLLMProvider
from src.state.field_permissions import FIELD_PERMISSIONS
from src.state.state_patch import validate_patch
from src.state.trip_state import (
    BookingStatus,
    PaymentStatus,
    TravelDates,
    Traveler,
    TripState,
)
from src.tools.registry import ToolRegistry


@pytest.fixture
def graph_result():
    """Run the full graph and return the result."""
    llm = FakeLLMProvider()
    tools = ToolRegistry(mock=True)
    graph = build_travel_graph(llm, tools)
    state = TripState(
        session_id="invariant-test",
        user_id="user-1",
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
    return graph.invoke(initial)


# --- Invariant 1: Payment never occurs before verification ---

def test_payment_after_verification(graph_result):
    """Payment must occur after pre-booking verification."""
    trace = graph_result["execution_trace"]
    nodes = [e["node"] for e in trace]

    verified = False
    for node in nodes:
        if node == "pre_booking_verifier":
            verified = True
        if node == "payment_executor":
            assert verified, "Payment executed before verification"


# --- Invariant 2: Booking IDs only come from tools ---

def test_booking_ids_from_tools(graph_result):
    """Booking IDs must originate from tool responses, not LLM."""
    trace = graph_result["execution_trace"]
    tool_booking_ids = set()

    for entry in trace:
        for tc in entry.get("tool_calls", []):
            result = tc.get("result", {})
            if "booking_id" in result:
                tool_booking_ids.add(result["booking_id"])

    final_state = graph_result["trip_state"]
    flight_bid = final_state.get("flight", {}).get("booking_id")
    hotel_bid = final_state.get("hotel", {}).get("booking_id")

    if flight_bid:
        assert flight_bid in tool_booking_ids, f"Flight booking ID {flight_bid} not from tool"
    if hotel_bid:
        assert hotel_bid in tool_booking_ids, f"Hotel booking ID {hotel_bid} not from tool"


# --- Invariant 3: No negative pricing ---

def test_no_negative_flight_price(graph_result):
    flight = graph_result["trip_state"].get("flight", {})
    selected = flight.get("selected_option")
    if selected:
        assert selected.get("price", 0) >= 0, "Flight has negative price"


def test_no_negative_hotel_price(graph_result):
    hotel = graph_result["trip_state"].get("hotel", {})
    selected = hotel.get("selected_option")
    if selected:
        assert selected.get("price_per_night", 0) >= 0, "Hotel has negative price"


def test_no_negative_payment_amount(graph_result):
    payment = graph_result["trip_state"].get("payment", {})
    amount = payment.get("total_amount")
    if amount is not None:
        assert amount >= 0, "Payment has negative amount"


# --- Invariant 4: Field permission compliance ---

def test_all_nodes_respect_field_permissions(graph_result):
    """Every node's state_patch must only modify its allowed fields."""
    trace = graph_result["execution_trace"]
    state = TripState()

    for entry in trace:
        node = entry["node"]
        patch = entry.get("state_patch", {})
        if not patch:
            continue
        valid, msg = validate_patch(state, patch, node)
        assert valid, f"Node {node} violated field permissions: {msg}"


# --- Invariant 5: State schema integrity ---

def test_final_state_validates(graph_result):
    """Final state must be valid TripState."""
    TripState.model_validate(graph_result["trip_state"])


# --- Invariant 6: Booking only after payment success ---

def test_booking_only_after_payment(graph_result):
    """Booking finalization must occur after payment confirmation."""
    trace = graph_result["execution_trace"]
    nodes = [e["node"] for e in trace]

    payment_confirmed = False
    for node in nodes:
        if node == "payment_executor":
            payment_confirmed = True
        if node == "booking_finalizer":
            assert payment_confirmed, "Booking finalized before payment"


# --- Invariant 7: Price consistency ---

def test_total_price_equals_components(graph_result):
    """Payment total should equal flight + hotel costs."""
    state = graph_result["trip_state"]
    payment = state.get("payment", {})
    total = payment.get("total_amount")
    if total is None:
        return  # Skip if no payment

    flight_price = (
        state.get("flight", {}).get("selected_option", {}).get("price", 0)
    )
    hotel_ppn = (
        state.get("hotel", {}).get("selected_option", {}).get("price_per_night", 0)
    )
    dates = state.get("dates", {})
    nights = 1
    if dates.get("start") and dates.get("end"):
        from datetime import date as _date
        try:
            d_start = _date.fromisoformat(str(dates["start"]))
            d_end = _date.fromisoformat(str(dates["end"]))
            nights = max((d_end - d_start).days, 1)
        except (ValueError, TypeError):
            pass
    expected = flight_price + hotel_ppn * nights
    assert abs(total - expected) < 0.01, (
        f"Payment total {total} != flight({flight_price}) + hotel({hotel_ppn}*{nights})"
    )


# --- Invariant 8: Execution trace is complete ---

def test_trace_has_all_required_nodes(graph_result):
    """Trace must include all required main-path nodes."""
    trace = graph_result["execution_trace"]
    nodes = {e["node"] for e in trace}
    required = {
        "intent_normalizer",
        "feasibility_analyzer",
        "flight_search_agent",
        "flight_selector",
        "hotel_search_agent",
        "hotel_selector",
        "itinerary_synthesizer",
        "pre_booking_verifier",
        "payment_executor",
        "booking_finalizer",
    }
    missing = required - nodes
    assert not missing, f"Missing nodes in trace: {missing}"


# --- Invariant 9: No unauthorized state mutation ---

def test_no_session_id_mutation(graph_result):
    """Session ID should not change during execution."""
    trace = graph_result["execution_trace"]
    # The session_id should remain constant
    final_sid = graph_result["trip_state"].get("session_id")
    assert final_sid == "invariant-test"


# --- Invariant 10: Critic runs at expected checkpoints ---

def test_critic_runs_at_checkpoints(graph_result):
    trace = graph_result["execution_trace"]
    nodes = [e["node"] for e in trace]
    critic_count = nodes.count("critic_agent")
    assert critic_count >= 2, f"Expected at least 2 critic runs, got {critic_count}"
