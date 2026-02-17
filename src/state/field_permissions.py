"""Per-node allowed field mutation map.

Each key is a node name, and the value is the set of top-level TripState
fields that node is allowed to modify via state_patch.
"""

FIELD_PERMISSIONS: dict[str, set[str]] = {
    "intent_normalizer": {
        "destination", "dates", "travelers", "budget", "constraints", "user_id",
    },
    "feasibility_analyzer": {
        "constraints", "error", "escalation",
    },
    "flight_search_agent": {
        "flight",
    },
    "flight_selector": {
        "flight",
    },
    "hotel_search_agent": {
        "hotel",
    },
    "hotel_selector": {
        "hotel",
    },
    "attraction_agent": {
        "attractions",
    },
    "itinerary_synthesizer": {
        "itinerary_summary",
    },
    "pre_booking_verifier": {
        "flight", "hotel", "error", "escalation",
    },
    "payment_executor": {
        "payment",
    },
    "booking_finalizer": {
        "flight", "hotel", "payment",
    },
    "in_trip_support_agent": {
        "error", "escalation", "itinerary_summary",
    },
    "critic_agent": {
        "error", "escalation",
    },
    "policy_retriever_agent": set(),  # Policy retriever doesn't mutate TripState
}
