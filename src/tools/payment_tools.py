"""Payment tools: create intent, confirm payment."""

from __future__ import annotations

import uuid
from typing import Any

from src.tools.base import BaseTool


class CreatePaymentIntentTool(BaseTool):
    name = "create_payment_intent"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        amount = kwargs.get("amount", 0.0)
        currency = kwargs.get("currency", "USD")
        idempotency_key = kwargs.get("idempotency_key", str(uuid.uuid4()))
        return {
            "payment_intent_id": f"pi-{uuid.uuid4().hex[:12]}",
            "amount": amount,
            "currency": currency,
            "idempotency_key": idempotency_key,
            "status": "intent_created",
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real payment intent not implemented")


class ConfirmPaymentTool(BaseTool):
    name = "confirm_payment"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        payment_intent_id = kwargs.get("payment_intent_id", "")
        return {
            "payment_intent_id": payment_intent_id,
            "status": "confirmed",
            "transaction_id": f"txn-{uuid.uuid4().hex[:12]}",
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real payment confirmation not implemented")
