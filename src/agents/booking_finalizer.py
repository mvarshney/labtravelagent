"""Booking finalizer agent - completes flight and hotel bookings."""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class BookingFinalizerAgent(BaseAgent):
    """Finalizes bookings by calling book_flight and book_hotel tools.

    Executes the actual booking operations after payment is confirmed.
    Sets booking_status to 'booked' for both flight and hotel.
    """

    agent_type: str = "booking_finalizer"
    prompt_file: str = "booking_finalizer.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Book flight and hotel via tools."""
        state: dict[str, Any] = json.loads(state_json)
        tool_calls: list[dict[str, Any]] = []

        flight_selected = state.get("flight", {}).get("selected_option", {})
        flight_booking = self.call_tool(
            "book_flight",
            flight_id=flight_selected.get("flight_id", ""),
            payment_id=state.get("payment", {}).get("payment_id", ""),
            travelers=state.get("travelers", []),
        )
        tool_calls.append({"tool": "book_flight", "result": flight_booking})

        hotel_selected = state.get("hotel", {}).get("selected_option", {})
        hotel_booking = self.call_tool(
            "book_hotel",
            hotel_id=hotel_selected.get("hotel_id", ""),
            payment_id=state.get("payment", {}).get("payment_id", ""),
            check_in=state.get("dates", {}).get("start", ""),
            check_out=state.get("dates", {}).get("end", ""),
        )
        tool_calls.append({"tool": "book_hotel", "result": hotel_booking})

        return AgentResult(
            state_patch={
                "flight": {
                    "booking_status": "booked",
                    "booking_id": flight_booking.get("booking_id", ""),
                },
                "hotel": {
                    "booking_status": "booked",
                    "booking_id": hotel_booking.get("booking_id", ""),
                },
            },
            next_edge="continue",
            confidence=1.0,
            escalation=False,
            tool_calls=tool_calls,
            reasoning="Flight and hotel booked successfully.",
        )
