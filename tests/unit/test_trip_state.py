"""Tests for TripState and sub-models."""

from datetime import date

from src.state.trip_state import (
    BookingStatus,
    FlightOption,
    FlightState,
    HotelState,
    PaymentState,
    PaymentStatus,
    TravelDates,
    Traveler,
    TripState,
)


def test_trip_state_defaults():
    state = TripState()
    assert state.session_id  # auto-generated UUID
    assert state.destination == ""
    assert state.flight.booking_status == BookingStatus.PENDING
    assert state.payment.status == PaymentStatus.NOT_STARTED
    assert state.travelers == []
    assert state.audit_log == []


def test_trip_state_with_data(sample_trip_state):
    assert sample_trip_state.destination == "Paris"
    assert sample_trip_state.budget == 3000.0
    assert len(sample_trip_state.travelers) == 1
    assert sample_trip_state.travelers[0].name == "Alice"


def test_trip_state_serialization(sample_trip_state):
    data = sample_trip_state.model_dump(mode="json")
    restored = TripState.model_validate(data)
    assert restored.destination == sample_trip_state.destination
    assert restored.session_id == sample_trip_state.session_id


def test_flight_option_model():
    opt = FlightOption(
        flight_id="FL-X",
        airline="TestAir",
        departure="LAX",
        arrival="LHR",
        departure_time="2025-07-01T10:00:00",
        arrival_time="2025-07-01T22:00:00",
        price=1200.0,
    )
    assert opt.stops == 0
    assert opt.currency == "USD"


def test_booking_status_enum():
    assert BookingStatus.PENDING.value == "pending"
    assert BookingStatus.BOOKED.value == "booked"


def test_payment_status_enum():
    assert PaymentStatus.NOT_STARTED.value == "not_started"
    assert PaymentStatus.CONFIRMED.value == "confirmed"


def test_travel_dates():
    dates = TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7), flex_window=2)
    assert dates.flex_window == 2


def test_trip_state_deep_copy(sample_trip_state):
    copy = sample_trip_state.model_copy(deep=True)
    copy.destination = "London"
    assert sample_trip_state.destination == "Paris"
