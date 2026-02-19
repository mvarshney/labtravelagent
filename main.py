from src.llm.fake_provider import FakeLLMProvider
from src.tools.registry import ToolRegistry
from src.graph.builder import build_travel_graph
from src.state.trip_state import TripState, TravelDates, Traveler
from datetime import date

# Build graph with fake LLM and mock tools
llm = FakeLLMProvider()
tools = ToolRegistry(mock=True)
graph = build_travel_graph(llm, tools)

# Create initial state
trip = TripState(
    user_id="user-1",
    destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)],
    budget=3000.0,
)

# Run the graph
result = graph.invoke({
    "trip_state": trip.model_dump(mode="json"),
    "current_node": "",
    "previous_node": "",
    "execution_trace": [],
    "critic_result": {},
    "error": "",
    "done": False,
})

# Inspect results
print(f"Nodes visited: {[e['node'] for e in result['execution_trace']]}")
print(f"Flight booked: {result['trip_state']['flight']['booking_id']}")
print(f"Hotel booked: {result['trip_state']['hotel']['booking_id']}")
print(f"Payment: {result['trip_state']['payment']['status']}")