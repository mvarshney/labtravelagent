"""Tests for field permissions."""

from src.state.field_permissions import FIELD_PERMISSIONS


def test_all_nodes_have_permissions():
    expected_nodes = [
        "intent_normalizer", "feasibility_analyzer", "flight_search_agent",
        "flight_selector", "hotel_search_agent", "hotel_selector",
        "attraction_agent", "itinerary_synthesizer", "pre_booking_verifier",
        "payment_executor", "booking_finalizer", "in_trip_support_agent",
        "critic_agent", "policy_retriever_agent",
    ]
    for node in expected_nodes:
        assert node in FIELD_PERMISSIONS, f"Missing permissions for {node}"


def test_payment_executor_only_touches_payment():
    assert FIELD_PERMISSIONS["payment_executor"] == {"payment"}


def test_flight_search_only_touches_flight():
    assert FIELD_PERMISSIONS["flight_search_agent"] == {"flight"}


def test_intent_normalizer_can_set_destination():
    assert "destination" in FIELD_PERMISSIONS["intent_normalizer"]


def test_critic_cannot_touch_payment():
    assert "payment" not in FIELD_PERMISSIONS["critic_agent"]
