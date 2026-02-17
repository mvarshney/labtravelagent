"""Shared test fixtures."""

from datetime import date

import pytest

from src.llm.fake_provider import FakeLLMProvider
from src.tools.registry import ToolRegistry
from src.state.trip_state import (
    BookingStatus,
    FlightOption,
    FlightState,
    HotelOption,
    HotelState,
    PaymentState,
    PaymentStatus,
    TravelDates,
    Traveler,
    TripState,
)


@pytest.fixture
def sample_trip_state() -> TripState:
    return TripState(
        session_id="test-session-001",
        user_id="user-42",
        destination="Paris",
        dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
        travelers=[Traveler(name="Alice", age=30)],
        budget=3000.0,
        constraints={"direct_flights_only": True},
    )


@pytest.fixture
def sample_flight_option() -> FlightOption:
    return FlightOption(
        flight_id="FL-001",
        airline="AirTest",
        departure="JFK",
        arrival="CDG",
        departure_time="2025-06-01T08:00:00",
        arrival_time="2025-06-01T20:00:00",
        price=850.0,
        stops=0,
        duration_minutes=720,
    )


@pytest.fixture
def sample_hotel_option() -> HotelOption:
    return HotelOption(
        hotel_id="HT-001",
        name="Hotel Test Paris",
        location="Paris, France",
        price_per_night=200.0,
        rating=4.5,
        amenities=["wifi", "breakfast"],
    )


@pytest.fixture
def booked_trip_state(
    sample_trip_state: TripState,
    sample_flight_option: FlightOption,
    sample_hotel_option: HotelOption,
) -> TripState:
    """A TripState that has completed booking."""
    state = sample_trip_state.model_copy(deep=True)
    state.flight = FlightState(
        options=[sample_flight_option],
        selected_option=sample_flight_option,
        booking_status=BookingStatus.BOOKED,
        booking_id="BK-FL-001",
    )
    state.hotel = HotelState(
        options=[sample_hotel_option],
        selected_option=sample_hotel_option,
        booking_status=BookingStatus.BOOKED,
        booking_id="BK-HT-001",
    )
    state.payment = PaymentState(
        status=PaymentStatus.CONFIRMED,
        idempotency_key="idem-001",
        payment_intent_id="pi-001",
        total_amount=2050.0,
    )
    return state


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def mock_tools() -> ToolRegistry:
    return ToolRegistry(mock=True)
