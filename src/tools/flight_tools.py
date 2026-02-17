"""Flight-related tools: search, verify price, book."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool

MOCK_DATA_DIR = Path(__file__).parent / "mock_data"


class SearchFlightsTool(BaseTool):
    name = "search_flights"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        data_path = MOCK_DATA_DIR / "flights.json"
        if data_path.exists():
            with open(data_path) as f:
                flights = json.load(f)
        else:
            flights = self._default_flights()
        return {"flights": flights, "count": len(flights)}

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real flight search not implemented")

    @staticmethod
    def _default_flights() -> list[dict]:
        return [
            {
                "flight_id": "FL-001",
                "airline": "AirFrance",
                "departure": "JFK",
                "arrival": "CDG",
                "departure_time": "2025-06-01T08:00:00",
                "arrival_time": "2025-06-01T20:00:00",
                "price": 850.0,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 720,
            },
            {
                "flight_id": "FL-002",
                "airline": "Delta",
                "departure": "JFK",
                "arrival": "CDG",
                "departure_time": "2025-06-01T12:00:00",
                "arrival_time": "2025-06-02T02:00:00",
                "price": 720.0,
                "currency": "USD",
                "stops": 1,
                "duration_minutes": 840,
            },
            {
                "flight_id": "FL-003",
                "airline": "United",
                "departure": "JFK",
                "arrival": "CDG",
                "departure_time": "2025-06-01T18:00:00",
                "arrival_time": "2025-06-02T08:00:00",
                "price": 950.0,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 840,
            },
        ]


class VerifyFlightPriceTool(BaseTool):
    name = "verify_flight_price"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        flight_id = kwargs.get("flight_id", "FL-001")
        original_price = kwargs.get("price", 850.0)
        return {
            "flight_id": flight_id,
            "price": original_price,
            "currency": "USD",
            "valid": True,
            "valid_until": (datetime.utcnow() + timedelta(minutes=15)).isoformat(),
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real flight price verification not implemented")


class BookFlightTool(BaseTool):
    name = "book_flight"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        flight_id = kwargs.get("flight_id", "FL-001")
        booking_id = f"BK-{flight_id}-{uuid.uuid4().hex[:8]}"
        return {
            "booking_id": booking_id,
            "flight_id": flight_id,
            "status": "booked",
            "confirmation_code": f"CONF-{uuid.uuid4().hex[:6].upper()}",
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real flight booking not implemented")
