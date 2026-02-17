"""Payment executor agent - deterministic payment processing (non-LLM)."""

from __future__ import annotations

import json
import uuid
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent


class PaymentExecutorAgent(BaseAgent):
    """Executes payment for the trip. Purely deterministic, no LLM calls.

    Creates a payment intent and confirms it via tool calls.
    Calculates total from flight + hotel prices. Never invokes LLM.
    """

    agent_type: str = "payment_executor"
    prompt_file: str = "payment_executor.txt"
    prompt_version: str = "1.0"

    def run(self, state_json: str) -> AgentResult:
        """Process payment deterministically without LLM."""
        state: dict[str, Any] = json.loads(state_json)
        tool_calls: list[dict[str, Any]] = []

        flight_price = (
            state.get("flight", {}).get("selected_option", {}).get("price", 0)
        )
        hotel_ppn = (
            state.get("hotel", {}).get("selected_option", {}).get("price_per_night", 0)
        )
        # Estimate nights from dates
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
        hotel_price = hotel_ppn * nights
        total_amount = flight_price + hotel_price

        idempotency_key = state.get("payment", {}).get(
            "idempotency_key", str(uuid.uuid4())
        )

        intent_result = self.call_tool(
            "create_payment_intent",
            amount=total_amount,
            currency="USD",
            idempotency_key=idempotency_key,
        )
        tool_calls.append({"tool": "create_payment_intent", "result": intent_result})

        payment_id = intent_result.get("payment_intent_id", "")
        confirm_result = self.call_tool(
            "confirm_payment",
            payment_id=payment_id,
            idempotency_key=idempotency_key,
        )
        tool_calls.append({"tool": "confirm_payment", "result": confirm_result})

        payment_success = confirm_result.get("status") == "confirmed"

        if not payment_success:
            return AgentResult(
                state_patch={
                    "payment": {
                        "status": "failed",
                        "idempotency_key": idempotency_key,
                        "payment_intent_id": payment_id,
                    },
                },
                next_edge="human_escalation",
                confidence=1.0,
                escalation=True,
                tool_calls=tool_calls,
                reasoning="Payment confirmation failed.",
            )

        return AgentResult(
            state_patch={
                "payment": {
                    "status": "confirmed",
                    "idempotency_key": idempotency_key,
                    "payment_intent_id": payment_id,
                    "total_amount": total_amount,
                },
            },
            next_edge="continue",
            confidence=1.0,
            escalation=False,
            tool_calls=tool_calls,
            reasoning="Payment processed successfully.",
        )
