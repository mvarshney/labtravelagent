"""Replay engine for deterministic replay of execution traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.observability.trace import ExecutionTrace, TraceEntry
from src.state.trip_state import TripState
from src.state.state_patch import apply_patch, validate_patch


@dataclass
class InvariantViolation:
    invariant: str
    details: str
    node: str


@dataclass
class ReplayResult:
    success: bool
    final_state: dict[str, Any]
    trace: ExecutionTrace
    violations: list[InvariantViolation]


class ReplayEngine:
    """Replays execution scenarios with mocked tools and fixed LLM responses.

    Validates invariants at each step.
    """

    def replay_scenario(
        self,
        scenario: dict[str, Any],
    ) -> ReplayResult:
        """Replay a scenario and check invariants."""
        initial_state = TripState.model_validate(scenario.get("initial_state", {}))
        steps = scenario.get("steps", [])
        trace = ExecutionTrace(session_id=scenario.get("session_id", "replay"))
        violations: list[InvariantViolation] = []

        current_state = initial_state
        seen_verified = False

        for step in steps:
            node = step["node"]
            patch = step.get("state_patch", {})
            tool_calls = step.get("tool_calls", [])

            # Check field permissions
            valid, msg = validate_patch(current_state, patch, node)
            if not valid:
                violations.append(InvariantViolation(
                    invariant="field_permissions",
                    details=msg,
                    node=node,
                ))

            new_state = apply_patch(current_state, patch)

            # Track verification/payment ordering
            if node == "pre_booking_verifier":
                seen_verified = True
            if node == "payment_executor" and not seen_verified:
                violations.append(InvariantViolation(
                    invariant="payment_before_verification",
                    details="Payment executed before price verification",
                    node=node,
                ))

            # Check no negative pricing
            if new_state.flight.selected_option and new_state.flight.selected_option.price < 0:
                violations.append(InvariantViolation(
                    invariant="negative_pricing",
                    details="Flight has negative price",
                    node=node,
                ))
            if new_state.hotel.selected_option and new_state.hotel.selected_option.price_per_night < 0:
                violations.append(InvariantViolation(
                    invariant="negative_pricing",
                    details="Hotel has negative price",
                    node=node,
                ))

            # Check booking only after payment
            if node == "booking_finalizer":
                has_payment = any(
                    s["node"] == "payment_executor"
                    for s in steps[:steps.index(step)]
                )
                if not has_payment:
                    violations.append(InvariantViolation(
                        invariant="booking_without_payment",
                        details="Booking finalized without payment step",
                        node=node,
                    ))

            # Check booking IDs come from tool calls
            if node == "booking_finalizer":
                tool_bid_set = set()
                for tc in tool_calls:
                    out = tc.get("output", tc.get("result", {}))
                    if isinstance(out, dict) and "booking_id" in out:
                        tool_bid_set.add(out["booking_id"])
                flight_bid = patch.get("flight", {}).get("booking_id")
                hotel_bid = patch.get("hotel", {}).get("booking_id")
                if flight_bid and flight_bid not in tool_bid_set:
                    violations.append(InvariantViolation(
                        invariant="booking_id_provenance",
                        details=f"Flight booking ID {flight_bid} not from tool calls",
                        node=node,
                    ))
                if hotel_bid and hotel_bid not in tool_bid_set:
                    violations.append(InvariantViolation(
                        invariant="booking_id_provenance",
                        details=f"Hotel booking ID {hotel_bid} not from tool calls",
                        node=node,
                    ))

            # Check negative pricing in flight options too
            for opt in new_state.flight.options:
                if opt.price < 0:
                    violations.append(InvariantViolation(
                        invariant="negative_pricing",
                        details=f"Flight option {opt.flight_id} has negative price",
                        node=node,
                    ))

            entry = TraceEntry(
                node=node,
                state_before=current_state.model_dump(mode="json"),
                state_after=new_state.model_dump(mode="json"),
                state_patch=patch,
                tool_calls=tool_calls,
                next_edge=step.get("next_edge", "continue"),
                confidence=step.get("confidence", 1.0),
            )
            trace.add_entry(entry)
            current_state = new_state

        return ReplayResult(
            success=len(violations) == 0,
            final_state=current_state.model_dump(mode="json"),
            trace=trace,
            violations=violations,
        )
