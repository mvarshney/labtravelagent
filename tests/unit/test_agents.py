"""Comprehensive unit tests for all 13 agents + PolicyRetrieverAgent."""

from __future__ import annotations

import json

import pytest

from src.agents import (
    AgentResult,
    AttractionAgent,
    BookingFinalizerAgent,
    CriticAgent,
    FeasibilityAnalyzerAgent,
    FlightSearchAgent,
    FlightSelectorAgent,
    HotelSearchAgent,
    HotelSelectorAgent,
    InTripSupportAgent,
    IntentNormalizerAgent,
    ItinerarySynthesizerAgent,
    PaymentExecutorAgent,
    PreBookingVerifierAgent,
)
from src.agents.policy_retriever_agent import PolicyRetrieverAgent
from src.llm.fake_provider import FakeLLMProvider
from src.state.state_patch import validate_patch
from src.state.trip_state import TripState
from src.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state_json(state: TripState) -> str:
    """Serialize a TripState to the JSON string agents expect."""
    return json.dumps(state.model_dump(mode="json"), default=str)


def _state_with_flight_and_hotel_selected(base: TripState) -> str:
    """Return state JSON with flight and hotel selected (needed by later agents)."""
    data = base.model_dump(mode="json")
    data["flight"] = {
        "options": [
            {
                "flight_id": "FL-001",
                "airline": "AirTest",
                "departure": "JFK",
                "arrival": "CDG",
                "departure_time": "2025-06-01T08:00:00",
                "arrival_time": "2025-06-01T20:00:00",
                "price": 850.0,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 720,
            }
        ],
        "selected_option": {
            "flight_id": "FL-001",
            "airline": "AirTest",
            "departure": "JFK",
            "arrival": "CDG",
            "departure_time": "2025-06-01T08:00:00",
            "arrival_time": "2025-06-01T20:00:00",
            "price": 850.0,
            "currency": "USD",
            "stops": 0,
            "duration_minutes": 720,
        },
        "booking_status": "selected",
        "booking_id": None,
        "pricing_valid_until": None,
    }
    data["hotel"] = {
        "options": [
            {
                "hotel_id": "HT-001",
                "name": "Hotel Test Paris",
                "location": "Paris, France",
                "price_per_night": 200.0,
                "currency": "USD",
                "rating": 4.5,
                "amenities": ["wifi", "breakfast"],
            }
        ],
        "selected_option": {
            "hotel_id": "HT-001",
            "name": "Hotel Test Paris",
            "location": "Paris, France",
            "price_per_night": 200.0,
            "currency": "USD",
            "rating": 4.5,
            "amenities": ["wifi", "breakfast"],
        },
        "booking_status": "selected",
        "booking_id": None,
    }
    data["payment"] = {
        "status": "not_started",
        "idempotency_key": None,
        "payment_intent_id": None,
        "total_amount": None,
        "currency": "USD",
    }
    return json.dumps(data, default=str)


def _state_with_payment_confirmed(base: TripState) -> str:
    """Return state JSON with payment confirmed (needed by BookingFinalizer)."""
    data = json.loads(_state_with_flight_and_hotel_selected(base))
    data["payment"] = {
        "status": "confirmed",
        "idempotency_key": "idem-test-001",
        "payment_intent_id": "pi-test-001",
        "total_amount": 2050.0,
        "currency": "USD",
    }
    data["flight"]["booking_status"] = "price_verified"
    data["hotel"]["booking_status"] = "price_verified"
    return json.dumps(data, default=str)


# ---------------------------------------------------------------------------
# 1. Every agent returns a valid AgentResult
# ---------------------------------------------------------------------------

class TestAgentResultValidity:
    """Each agent must return a proper AgentResult instance."""

    def test_intent_normalizer_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = IntentNormalizerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_feasibility_analyzer_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = FeasibilityAnalyzerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_flight_search_returns_agent_result(self, fake_llm, mock_tools, sample_trip_state):
        agent = FlightSearchAgent(fake_llm, mock_tools)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_flight_selector_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = FlightSelectorAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_hotel_search_returns_agent_result(self, fake_llm, mock_tools, sample_trip_state):
        agent = HotelSearchAgent(fake_llm, mock_tools)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_hotel_selector_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = HotelSelectorAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_attraction_agent_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = AttractionAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_itinerary_synthesizer_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = ItinerarySynthesizerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_pre_booking_verifier_returns_agent_result(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PreBookingVerifierAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        result = agent.run(state_json)
        assert isinstance(result, AgentResult)

    def test_payment_executor_returns_agent_result(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PaymentExecutorAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        result = agent.run(state_json)
        assert isinstance(result, AgentResult)

    def test_booking_finalizer_returns_agent_result(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = BookingFinalizerAgent(fake_llm, mock_tools)
        state_json = _state_with_payment_confirmed(sample_trip_state)
        result = agent.run(state_json)
        assert isinstance(result, AgentResult)

    def test_in_trip_support_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = InTripSupportAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_critic_agent_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = CriticAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)

    def test_policy_retriever_returns_agent_result(self, fake_llm, sample_trip_state):
        agent = PolicyRetrieverAgent(fake_llm, policy_retriever=None)
        result = agent.run(_state_json(sample_trip_state))
        assert isinstance(result, AgentResult)


# ---------------------------------------------------------------------------
# 2. Each agent's state_patch only contains allowed fields
# ---------------------------------------------------------------------------

class TestStatePatchPermissions:
    """State patches must only touch fields allowed for the node."""

    def test_intent_normalizer_patch_allowed(self, fake_llm, sample_trip_state):
        agent = IntentNormalizerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "intent_normalizer")
        assert valid, msg

    def test_feasibility_analyzer_patch_allowed(self, fake_llm, sample_trip_state):
        agent = FeasibilityAnalyzerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "feasibility_analyzer")
        assert valid, msg

    def test_flight_search_patch_allowed(self, fake_llm, mock_tools, sample_trip_state):
        agent = FlightSearchAgent(fake_llm, mock_tools)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "flight_search_agent")
        assert valid, msg

    def test_flight_selector_patch_allowed(self, fake_llm, sample_trip_state):
        agent = FlightSelectorAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "flight_selector")
        assert valid, msg

    def test_hotel_search_patch_allowed(self, fake_llm, mock_tools, sample_trip_state):
        agent = HotelSearchAgent(fake_llm, mock_tools)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "hotel_search_agent")
        assert valid, msg

    def test_hotel_selector_patch_allowed(self, fake_llm, sample_trip_state):
        agent = HotelSelectorAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "hotel_selector")
        assert valid, msg

    def test_attraction_agent_patch_allowed(self, fake_llm, sample_trip_state):
        agent = AttractionAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "attraction_agent")
        assert valid, msg

    def test_itinerary_synthesizer_patch_allowed(self, fake_llm, sample_trip_state):
        agent = ItinerarySynthesizerAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(
            sample_trip_state, result.state_patch, "itinerary_synthesizer"
        )
        assert valid, msg

    def test_pre_booking_verifier_patch_allowed(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PreBookingVerifierAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        result = agent.run(state_json)
        valid, msg = validate_patch(
            sample_trip_state, result.state_patch, "pre_booking_verifier"
        )
        assert valid, msg

    def test_payment_executor_patch_allowed(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PaymentExecutorAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        result = agent.run(state_json)
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "payment_executor")
        assert valid, msg

    def test_booking_finalizer_patch_allowed(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = BookingFinalizerAgent(fake_llm, mock_tools)
        state_json = _state_with_payment_confirmed(sample_trip_state)
        result = agent.run(state_json)
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "booking_finalizer")
        assert valid, msg

    def test_in_trip_support_patch_allowed(self, fake_llm, sample_trip_state):
        agent = InTripSupportAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(
            sample_trip_state, result.state_patch, "in_trip_support_agent"
        )
        assert valid, msg

    def test_critic_agent_patch_allowed(self, fake_llm, sample_trip_state):
        agent = CriticAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(sample_trip_state, result.state_patch, "critic_agent")
        assert valid, msg

    def test_policy_retriever_patch_allowed(self, fake_llm, sample_trip_state):
        agent = PolicyRetrieverAgent(fake_llm, policy_retriever=None)
        result = agent.run(_state_json(sample_trip_state))
        valid, msg = validate_patch(
            sample_trip_state, result.state_patch, "policy_retriever_agent"
        )
        assert valid, msg


# ---------------------------------------------------------------------------
# 3. PaymentExecutorAgent is deterministic (no LLM call)
# ---------------------------------------------------------------------------

class TestPaymentExecutorDeterministic:
    """PaymentExecutorAgent must never invoke the LLM."""

    def test_payment_executor_does_not_call_llm(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PaymentExecutorAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)

        fake_llm.reset()
        agent.run(state_json)

        assert fake_llm.call_counts.get("payment_executor", 0) == 0, (
            "PaymentExecutorAgent should not call the LLM"
        )


# ---------------------------------------------------------------------------
# 4. FlightSearchAgent calls search_flights tool
# ---------------------------------------------------------------------------

class TestFlightSearchToolCall:
    """FlightSearchAgent must invoke the search_flights tool."""

    def test_flight_search_calls_search_flights(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = FlightSearchAgent(fake_llm, mock_tools)
        mock_tools.clear_all_logs()

        agent.run(_state_json(sample_trip_state))

        search_tool = mock_tools.get("search_flights")
        assert len(search_tool.call_log) >= 1, (
            "FlightSearchAgent must call search_flights at least once"
        )


# ---------------------------------------------------------------------------
# 5. HotelSearchAgent calls search_hotels tool
# ---------------------------------------------------------------------------

class TestHotelSearchToolCall:
    """HotelSearchAgent must invoke the search_hotels tool."""

    def test_hotel_search_calls_search_hotels(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = HotelSearchAgent(fake_llm, mock_tools)
        mock_tools.clear_all_logs()

        agent.run(_state_json(sample_trip_state))

        search_tool = mock_tools.get("search_hotels")
        assert len(search_tool.call_log) >= 1, (
            "HotelSearchAgent must call search_hotels at least once"
        )


# ---------------------------------------------------------------------------
# 6. PreBookingVerifierAgent calls verify tools
# ---------------------------------------------------------------------------

class TestPreBookingVerifierToolCalls:
    """PreBookingVerifierAgent must call both verify tools."""

    def test_pre_booking_verifier_calls_verify_flight_price(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PreBookingVerifierAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        mock_tools.clear_all_logs()

        agent.run(state_json)

        verify_flight = mock_tools.get("verify_flight_price")
        assert len(verify_flight.call_log) >= 1, (
            "PreBookingVerifierAgent must call verify_flight_price"
        )

    def test_pre_booking_verifier_calls_verify_hotel(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = PreBookingVerifierAgent(fake_llm, mock_tools)
        state_json = _state_with_flight_and_hotel_selected(sample_trip_state)
        mock_tools.clear_all_logs()

        agent.run(state_json)

        verify_hotel = mock_tools.get("verify_hotel")
        assert len(verify_hotel.call_log) >= 1, (
            "PreBookingVerifierAgent must call verify_hotel"
        )


# ---------------------------------------------------------------------------
# 7. BookingFinalizerAgent calls book tools
# ---------------------------------------------------------------------------

class TestBookingFinalizerToolCalls:
    """BookingFinalizerAgent must call both book tools."""

    def test_booking_finalizer_calls_book_flight(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = BookingFinalizerAgent(fake_llm, mock_tools)
        state_json = _state_with_payment_confirmed(sample_trip_state)
        mock_tools.clear_all_logs()

        agent.run(state_json)

        book_flight = mock_tools.get("book_flight")
        assert len(book_flight.call_log) >= 1, (
            "BookingFinalizerAgent must call book_flight"
        )

    def test_booking_finalizer_calls_book_hotel(
        self, fake_llm, mock_tools, sample_trip_state
    ):
        agent = BookingFinalizerAgent(fake_llm, mock_tools)
        state_json = _state_with_payment_confirmed(sample_trip_state)
        mock_tools.clear_all_logs()

        agent.run(state_json)

        book_hotel = mock_tools.get("book_hotel")
        assert len(book_hotel.call_log) >= 1, (
            "BookingFinalizerAgent must call book_hotel"
        )


# ---------------------------------------------------------------------------
# 8. CriticAgent returns reasoning field
# ---------------------------------------------------------------------------

class TestCriticAgentReasoning:
    """CriticAgent must always populate the reasoning field."""

    def test_critic_agent_has_reasoning(self, fake_llm, sample_trip_state):
        agent = CriticAgent(fake_llm)
        result = agent.run(_state_json(sample_trip_state))

        assert result.reasoning, "CriticAgent must return a non-empty reasoning field"
        assert isinstance(result.reasoning, str)


# ---------------------------------------------------------------------------
# 9. PolicyRetrieverAgent with no retriever returns "no policy found"
# ---------------------------------------------------------------------------

class TestPolicyRetrieverNoPolicies:
    """PolicyRetrieverAgent without a retriever must return 'no policy found'."""

    def test_policy_retriever_no_retriever_returns_no_policy(
        self, fake_llm, sample_trip_state
    ):
        agent = PolicyRetrieverAgent(fake_llm, policy_retriever=None)
        result = agent.run(_state_json(sample_trip_state))

        assert "no policy found" in result.reasoning.lower(), (
            "PolicyRetrieverAgent with no retriever must indicate 'no policy found'"
        )

    def test_policy_retriever_empty_state_patch(self, fake_llm, sample_trip_state):
        agent = PolicyRetrieverAgent(fake_llm, policy_retriever=None)
        result = agent.run(_state_json(sample_trip_state))

        assert result.state_patch == {}, (
            "PolicyRetrieverAgent should not mutate TripState"
        )
