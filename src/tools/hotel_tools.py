"""Hotel-related tools: search, verify, book."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool

MOCK_DATA_DIR = Path(__file__).parent / "mock_data"


class SearchHotelsTool(BaseTool):
    name = "search_hotels"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        data_path = MOCK_DATA_DIR / "hotels.json"
        if data_path.exists():
            with open(data_path) as f:
                hotels = json.load(f)
        else:
            hotels = self._default_hotels()
        return {"hotels": hotels, "count": len(hotels)}

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real hotel search not implemented")

    @staticmethod
    def _default_hotels() -> list[dict]:
        return [
            {
                "hotel_id": "HT-001",
                "name": "Hotel Le Marais",
                "location": "Paris, France",
                "price_per_night": 200.0,
                "currency": "USD",
                "rating": 4.5,
                "amenities": ["wifi", "breakfast", "gym"],
            },
            {
                "hotel_id": "HT-002",
                "name": "Paris Budget Inn",
                "location": "Paris, France",
                "price_per_night": 120.0,
                "currency": "USD",
                "rating": 3.8,
                "amenities": ["wifi"],
            },
            {
                "hotel_id": "HT-003",
                "name": "Luxury Palace Paris",
                "location": "Paris, France",
                "price_per_night": 450.0,
                "currency": "USD",
                "rating": 4.9,
                "amenities": ["wifi", "breakfast", "spa", "pool", "gym"],
            },
        ]


class VerifyHotelTool(BaseTool):
    name = "verify_hotel"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        hotel_id = kwargs.get("hotel_id", "HT-001")
        return {
            "hotel_id": hotel_id,
            "available": True,
            "price_per_night": kwargs.get("price_per_night", 200.0),
            "currency": "USD",
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real hotel verification not implemented")


class BookHotelTool(BaseTool):
    name = "book_hotel"

    def _execute_mock(self, **kwargs: Any) -> dict[str, Any]:
        hotel_id = kwargs.get("hotel_id", "HT-001")
        booking_id = f"BK-{hotel_id}-{uuid.uuid4().hex[:8]}"
        return {
            "booking_id": booking_id,
            "hotel_id": hotel_id,
            "status": "booked",
            "confirmation_code": f"CONF-{uuid.uuid4().hex[:6].upper()}",
        }

    def _execute_real(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("Real hotel booking not implemented")
