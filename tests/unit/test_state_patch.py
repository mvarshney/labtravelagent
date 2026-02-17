"""Tests for state patch utilities."""

from src.state.state_patch import apply_patch, diff_states, validate_patch
from src.state.trip_state import BookingStatus, TripState


def test_apply_patch_simple(sample_trip_state):
    new = apply_patch(sample_trip_state, {"destination": "London"})
    assert new.destination == "London"
    assert sample_trip_state.destination == "Paris"  # original unchanged


def test_apply_patch_nested_dict(sample_trip_state):
    new = apply_patch(sample_trip_state, {
        "flight": {"booking_status": "searching"}
    })
    assert new.flight.booking_status == BookingStatus.SEARCHING


def test_apply_patch_preserves_other_fields(sample_trip_state):
    new = apply_patch(sample_trip_state, {"destination": "Rome"})
    assert new.budget == sample_trip_state.budget
    assert new.session_id == sample_trip_state.session_id


def test_validate_patch_allowed():
    state = TripState()
    valid, msg = validate_patch(state, {"destination": "Tokyo"}, "intent_normalizer")
    assert valid is True
    assert msg == ""


def test_validate_patch_disallowed():
    state = TripState()
    valid, msg = validate_patch(
        state, {"payment": {"status": "confirmed"}}, "flight_search_agent"
    )
    assert valid is False
    assert "disallowed" in msg


def test_validate_patch_unknown_node():
    state = TripState()
    valid, msg = validate_patch(state, {"destination": "X"}, "nonexistent_node")
    assert valid is False
    assert "Unknown node" in msg


def test_validate_patch_allows_audit_log():
    state = TripState()
    valid, _ = validate_patch(state, {"audit_log": []}, "flight_search_agent")
    assert valid is True


def test_validate_patch_allows_current_node():
    state = TripState()
    valid, _ = validate_patch(
        state, {"current_node": "x"}, "flight_search_agent"
    )
    assert valid is True


def test_diff_states_no_change(sample_trip_state):
    copy = sample_trip_state.model_copy(deep=True)
    diff = diff_states(sample_trip_state, copy)
    assert diff == {}


def test_diff_states_detects_change(sample_trip_state):
    new = apply_patch(sample_trip_state, {"destination": "Berlin"})
    diff = diff_states(sample_trip_state, new)
    assert len(diff) > 0


def test_apply_patch_list_field(sample_trip_state):
    new = apply_patch(sample_trip_state, {
        "attractions": [{"attraction_id": "A1", "name": "Eiffel Tower",
                         "location": "Paris", "price": 25.0}]
    })
    assert len(new.attractions) == 1
    assert new.attractions[0].name == "Eiffel Tower"
