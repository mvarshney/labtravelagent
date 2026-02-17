"""Build the travel booking LangGraph."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.agents.intent_normalizer import IntentNormalizerAgent
from src.agents.feasibility_analyzer import FeasibilityAnalyzerAgent
from src.agents.flight_search_agent import FlightSearchAgent
from src.agents.flight_selector import FlightSelectorAgent
from src.agents.hotel_search_agent import HotelSearchAgent
from src.agents.hotel_selector import HotelSelectorAgent
from src.agents.attraction_agent import AttractionAgent
from src.agents.itinerary_synthesizer import ItinerarySynthesizerAgent
from src.agents.pre_booking_verifier import PreBookingVerifierAgent
from src.agents.payment_executor import PaymentExecutorAgent
from src.agents.booking_finalizer import BookingFinalizerAgent
from src.agents.critic_agent import CriticAgent
from src.graph.edges import (
    after_critic_flight,
    after_critic_final,
    after_critic_pre_booking,
    after_payment_executor,
    after_pre_booking_verifier,
)
from src.graph.graph_state import GraphState
from src.graph.nodes import create_node_function
from src.llm.base import LLMProvider
from src.tools.registry import ToolRegistry


def build_travel_graph(
    llm: LLMProvider,
    tool_registry: ToolRegistry,
) -> StateGraph:
    """Build and compile the travel booking graph.

    Returns a compiled LangGraph StateGraph.
    """
    # Create agents
    intent = IntentNormalizerAgent(llm)
    feasibility = FeasibilityAnalyzerAgent(llm)
    flight_search = FlightSearchAgent(llm, tool_registry)
    flight_selector = FlightSelectorAgent(llm)
    hotel_search = HotelSearchAgent(llm, tool_registry)
    hotel_selector = HotelSelectorAgent(llm)
    attraction = AttractionAgent(llm)
    itinerary = ItinerarySynthesizerAgent(llm)
    pre_booking = PreBookingVerifierAgent(llm, tool_registry)
    payment = PaymentExecutorAgent(llm, tool_registry)
    finalizer = BookingFinalizerAgent(llm, tool_registry)

    # Critic reused at 3 positions
    critic_flight = CriticAgent(llm)
    critic_pre_booking = CriticAgent(llm)
    critic_final = CriticAgent(llm)

    # Build graph
    graph = StateGraph(GraphState)

    # Add nodes
    graph.add_node("intent_normalizer", create_node_function(intent))
    graph.add_node("feasibility_analyzer", create_node_function(feasibility))
    graph.add_node("flight_search_agent", create_node_function(flight_search))
    graph.add_node("critic_flight", create_node_function(critic_flight))
    graph.add_node("flight_selector", create_node_function(flight_selector))
    graph.add_node("hotel_search_agent", create_node_function(hotel_search))
    graph.add_node("hotel_selector", create_node_function(hotel_selector))
    graph.add_node("attraction_agent", create_node_function(attraction))
    graph.add_node("itinerary_synthesizer", create_node_function(itinerary))
    graph.add_node("pre_booking_verifier", create_node_function(pre_booking))
    graph.add_node("critic_pre_booking", create_node_function(critic_pre_booking))
    graph.add_node("payment_executor", create_node_function(payment))
    graph.add_node("booking_finalizer", create_node_function(finalizer))
    graph.add_node("critic_final", create_node_function(critic_final))

    # Set entry point
    graph.set_entry_point("intent_normalizer")

    # Linear edges
    graph.add_edge("intent_normalizer", "feasibility_analyzer")
    graph.add_edge("feasibility_analyzer", "flight_search_agent")
    graph.add_edge("flight_search_agent", "critic_flight")
    graph.add_edge("flight_selector", "hotel_search_agent")
    graph.add_edge("hotel_search_agent", "hotel_selector")
    graph.add_edge("hotel_selector", "attraction_agent")
    graph.add_edge("attraction_agent", "itinerary_synthesizer")
    graph.add_edge("itinerary_synthesizer", "pre_booking_verifier")

    # Conditional edges
    graph.add_conditional_edges(
        "critic_flight",
        after_critic_flight,
        {
            "flight_selector": "flight_selector",
            "flight_search_agent": "flight_search_agent",
        },
    )

    graph.add_conditional_edges(
        "pre_booking_verifier",
        after_pre_booking_verifier,
        {
            "critic_pre_booking": "critic_pre_booking",
            "flight_search_agent": "flight_search_agent",
        },
    )

    graph.add_conditional_edges(
        "critic_pre_booking",
        after_critic_pre_booking,
        {
            "payment_executor": "payment_executor",
            "pre_booking_verifier": "pre_booking_verifier",
        },
    )

    graph.add_conditional_edges(
        "payment_executor",
        after_payment_executor,
        {
            "booking_finalizer": "booking_finalizer",
            "human_escalation": END,
        },
    )

    graph.add_edge("booking_finalizer", "critic_final")

    graph.add_conditional_edges(
        "critic_final",
        after_critic_final,
        {
            "done": END,
            "booking_finalizer": "booking_finalizer",
        },
    )

    return graph.compile()
