"""Pre-booking verifier agent - validates prices before booking."""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class PreBookingVerifierAgent(BaseAgent):
    """Verifies flight and hotel prices are still valid before booking.

    Calls verify_flight_price and verify_hotel tools. If prices have
    changed, reroutes back to flight_search_agent.
    """

    agent_type: str = "pre_booking_verifier"
    prompt_file: str = "pre_booking_verifier.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Verify prices via tools before proceeding to payment."""
        state: dict[str, Any] = json.loads(state_json)
        tool_calls: list[dict[str, Any]] = []

        flight_selected = state.get("flight", {}).get("selected_option", {})
        flight_verify = self.call_tool(
            "verify_flight_price",
            flight_id=flight_selected.get("flight_id", ""),
            price=flight_selected.get("price", 0),
        )
        tool_calls.append({"tool": "verify_flight_price", "result": flight_verify})

        hotel_selected = state.get("hotel", {}).get("selected_option", {})
        hotel_verify = self.call_tool(
            "verify_hotel",
            hotel_id=hotel_selected.get("hotel_id", ""),
            price_per_night=hotel_selected.get("price_per_night", 0),
        )
        tool_calls.append({"tool": "verify_hotel", "result": hotel_verify})

        flight_valid = flight_verify.get("valid", True)
        hotel_valid = hotel_verify.get("available", True)

        if not flight_valid or not hotel_valid:
            return AgentResult(
                state_patch={"flight": {"booking_status": "price_expired"}},
                next_edge="flight_search_agent",
                confidence=0.9,
                escalation=False,
                tool_calls=tool_calls,
                reasoning="Price changed since selection; re-searching.",
            )

        return AgentResult(
            state_patch={
                "flight": {"booking_status": "price_verified"},
                "hotel": {"booking_status": "price_verified"},
            },
            next_edge="continue",
            confidence=1.0,
            escalation=False,
            tool_calls=tool_calls,
            reasoning="All prices verified successfully.",
        )
