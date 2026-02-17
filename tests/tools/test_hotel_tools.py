"""Contract tests for hotel tools."""

from src.tools.hotel_tools import BookHotelTool, SearchHotelsTool, VerifyHotelTool


class TestSearchHotels:
    def test_returns_hotels(self):
        tool = SearchHotelsTool(mock=True)
        result = tool.execute(destination="Paris")
        assert "hotels" in result
        assert result["count"] > 0

    def test_hotel_schema(self):
        tool = SearchHotelsTool(mock=True)
        result = tool.execute(destination="Paris")
        hotel = result["hotels"][0]
        required = {"hotel_id", "name", "location", "price_per_night", "currency"}
        assert required.issubset(set(hotel.keys()))

    def test_idempotent_search(self):
        tool = SearchHotelsTool(mock=True)
        r1 = tool.execute(destination="Paris")
        r2 = tool.execute(destination="Paris")
        assert r1["count"] == r2["count"]


class TestVerifyHotel:
    def test_verify_returns_available(self):
        tool = VerifyHotelTool(mock=True)
        result = tool.execute(hotel_id="HT-001", price_per_night=200.0)
        assert result["available"] is True
        assert result["hotel_id"] == "HT-001"

    def test_verify_schema(self):
        tool = VerifyHotelTool(mock=True)
        result = tool.execute(hotel_id="HT-001")
        required = {"hotel_id", "available", "price_per_night", "currency"}
        assert required.issubset(set(result.keys()))


class TestBookHotel:
    def test_book_returns_booking_id(self):
        tool = BookHotelTool(mock=True)
        result = tool.execute(hotel_id="HT-001")
        assert "booking_id" in result
        assert result["status"] == "booked"

    def test_book_generates_unique_ids(self):
        tool = BookHotelTool(mock=True)
        r1 = tool.execute(hotel_id="HT-001")
        r2 = tool.execute(hotel_id="HT-001")
        assert r1["booking_id"] != r2["booking_id"]
