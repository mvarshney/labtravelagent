"""Conditional edge functions for the travel booking graph."""

from __future__ import annotations

from src.graph.graph_state import GraphState


def after_pre_booking_verifier(state: GraphState) -> str:
    """Route after pre-booking verification.

    If price expired, go back to flight search. Otherwise continue.
    """
    trip_state = state.get("trip_state", {})
    flight = trip_state.get("flight", {})

    if flight.get("booking_status") == "price_verified":
        return "critic_pre_booking"
    if state.get("error"):
        return "flight_search_agent"
    return "critic_pre_booking"


def after_payment_executor(state: GraphState) -> str:
    """Route after payment.

    If payment failed, escalate. Otherwise continue to finalizer.
    """
    trip_state = state.get("trip_state", {})
    payment = trip_state.get("payment", {})

    if payment.get("status") == "confirmed":
        return "booking_finalizer"
    return "human_escalation"


def after_critic(state: GraphState) -> str:
    """Route after critic check.

    If critic passes, continue to next node. If fails, reroute.
    """
    critic = state.get("critic_result", {})

    if critic.get("pass", True):
        return "continue"
    return "reroute"


def after_critic_flight(state: GraphState) -> str:
    """Critic checkpoint after flight search."""
    critic = state.get("critic_result", {})
    if critic.get("pass", True):
        return "flight_selector"
    return "flight_search_agent"


def after_critic_pre_booking(state: GraphState) -> str:
    """Critic checkpoint after pre-booking verification."""
    critic = state.get("critic_result", {})
    if critic.get("pass", True):
        return "payment_executor"
    return "pre_booking_verifier"


def after_critic_final(state: GraphState) -> str:
    """Critic checkpoint before booking finalization."""
    critic = state.get("critic_result", {})
    if critic.get("pass", True):
        return "done"
    return "booking_finalizer"
