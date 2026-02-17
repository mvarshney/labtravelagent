"""Contract tests for flight tools."""

from src.tools.flight_tools import BookFlightTool, SearchFlightsTool, VerifyFlightPriceTool


class TestSearchFlights:
    def test_returns_flights(self):
        tool = SearchFlightsTool(mock=True)
        result = tool.execute(origin="JFK", destination="CDG")
        assert "flights" in result
        assert "count" in result
        assert result["count"] > 0

    def test_flight_schema(self):
        tool = SearchFlightsTool(mock=True)
        result = tool.execute(origin="JFK", destination="CDG")
        flight = result["flights"][0]
        required = {"flight_id", "airline", "departure", "arrival", "price", "currency"}
        assert required.issubset(set(flight.keys()))

    def test_logs_call(self):
        tool = SearchFlightsTool(mock=True)
        tool.execute(origin="JFK", destination="CDG")
        assert len(tool.call_log) == 1
        assert tool.call_log[0].tool_name == "search_flights"
        assert tool.call_log[0].mock is True

    def test_idempotent_search(self):
        tool = SearchFlightsTool(mock=True)
        r1 = tool.execute(origin="JFK", destination="CDG")
        r2 = tool.execute(origin="JFK", destination="CDG")
        assert r1["count"] == r2["count"]


class TestVerifyFlightPrice:
    def test_verify_returns_valid(self):
        tool = VerifyFlightPriceTool(mock=True)
        result = tool.execute(flight_id="FL-001", price=850.0)
        assert result["valid"] is True
        assert result["flight_id"] == "FL-001"
        assert "valid_until" in result

    def test_verify_schema(self):
        tool = VerifyFlightPriceTool(mock=True)
        result = tool.execute(flight_id="FL-001", price=850.0)
        required = {"flight_id", "price", "currency", "valid", "valid_until"}
        assert required.issubset(set(result.keys()))


class TestBookFlight:
    def test_book_returns_booking_id(self):
        tool = BookFlightTool(mock=True)
        result = tool.execute(flight_id="FL-001")
        assert "booking_id" in result
        assert result["status"] == "booked"
        assert result["booking_id"].startswith("BK-FL-001")

    def test_book_generates_unique_ids(self):
        tool = BookFlightTool(mock=True)
        r1 = tool.execute(flight_id="FL-001")
        r2 = tool.execute(flight_id="FL-001")
        assert r1["booking_id"] != r2["booking_id"]

    def test_book_schema(self):
        tool = BookFlightTool(mock=True)
        result = tool.execute(flight_id="FL-001")
        required = {"booking_id", "flight_id", "status", "confirmation_code"}
        assert required.issubset(set(result.keys()))
