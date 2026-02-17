Project: Agentic Travel Booking System
=============================================
# Objective

Build a production-grade, multi-agent travel booking system using:

* LangGraph for orchestration
* Structured system prompts for each sub-agent
* Deterministic macro-level graph flow with bounded agentic flexibility
* Strict JSON contracts
* Replay-based regression testing
* At least one RAG-powered policy assistant

This is not a demo chatbot.
This is an agentic transactional system with financial correctness requirements.

# 1. High-Level Goals
The system must:

Book flights

Book hotels

Optionally book attractions

Support in-trip issues

Maintain canonical TripState in database

Enforce strict state mutation rules

Provide deterministic replay and regression testing

Include at least one RAG-backed policy retrieval module

Include a critic/validator agent

Be fully testable in offline mode with mocked tools

# 2. Architecture Principles
## 2.1 Macro Determinism, Micro Autonomy

Graph structure is predefined.

Individual nodes may contain LLM reasoning.

Nodes may suggest next edge, but graph controller validates legality.

No free-form autonomous agent loops.

## 2.2 Canonical State

All agents operate on a shared TripState object.

LLMs:

Read state snapshot

Produce state_patch

Never directly mutate DB

State is authoritative in storage layer.

## 2.3 Financial Safety

LLMs must never:

Generate booking IDs

Construct raw payment payloads

Invent pricing

Bypass verification node

All booking/payment operations must go through deterministic tool layer.


# 4. Core State Schema

Implement strict Pydantic models.

TripState

Fields:

session_id

user_id

destination

dates {start, end, flex_window}

travelers[]

budget

constraints

flight { options[], selected_option, pricing_valid_until, booking_status }

hotel { options[], selected_option, booking_status }

attractions[]

payment { status, idempotency_key }

itinerary_summary

audit_log[]

State must support diffing.

Implement:

apply_patch(old_state, state_patch) -> new_state
validate_patch(old_state, state_patch) -> bool

Disallow unauthorized mutations per node.

# 5. LangGraph Implementation

Use LangGraph to define graph.

Required Nodes

IntentNormalizer

FeasibilityAnalyzer

FlightSearchAgent

FlightSelector

HotelSearchAgent

HotelSelector

AttractionAgent

ItinerarySynthesizer

PreBookingVerifier

PaymentExecutor (non-LLM wrapper)

BookingFinalizer

InTripSupportAgent

CriticAgent

## 5.1 Graph Rules

Edges must be defined explicitly.

Example:

IntentNormalizer → FeasibilityAnalyzer
FeasibilityAnalyzer → FlightSearchAgent
FlightSearchAgent → FlightSelector
FlightSelector → HotelSearchAgent
HotelSearchAgent → HotelSelector
HotelSelector → ItinerarySynthesizer
ItinerarySynthesizer → PreBookingVerifier
PreBookingVerifier → PaymentExecutor
PaymentExecutor → BookingFinalizer

Conditional edges:

PreBookingVerifier → FlightSearchAgent (if price expired)
PaymentExecutor → HumanEscalation (if failure)

Nodes may suggest next_edge, but graph must verify it is valid from current node.

# 6. System Prompt Requirements

Each LLM agent must have:

Dedicated system prompt file under agents/prompts/

Version number

Explicit authority boundaries

Explicit allowed state fields

Explicit tool usage rules

Strict JSON-only output requirement

Prompt must define:

{
  "state_patch": {},
  "next_edge": "...",
  "confidence": 0.0-1.0,
  "escalation": false
}

Prompts must prohibit:

Free text

Hallucinated IDs

Price estimation

Prompt version must be logged per execution.

# 7. Tool Layer

All tools must:

Have strict input/output schema

Support mock mode

Log all calls

Support deterministic replay

Required tools:

search_flights()

verify_flight_price()

book_flight()

search_hotels()

verify_hotel()

book_hotel()

create_payment_intent()

confirm_payment()

# 8. RAG Integration

Implement at least one RAG-backed module.

Use Case: Airline Policy & Refund Rules

Create:

PolicyRetrieverAgent

Backed by vector store over:

Airline cancellation policies

Baggage rules

Change fees

Refund conditions

Flow:

InTripSupportAgent → PolicyRetrieverAgent

RAG Requirements:

Chunk documents

Embed with chosen embedding model

Store in local vector DB

Retrieve top-k passages

Provide citations in structured format

RAG must not hallucinate policies.

If no relevant context found:

Explicitly return “no policy found”

# 9. Critic Agent

Implement CriticAgent.

Input:

Full prompt

Tool traces

State diff

Output:

pass/fail

risk_score

reasoning_summary

Critic runs:

After FlightSearchAgent

After PreBookingVerifier

Before BookingFinalizer

If fail:

Graph reroutes to offending node with critic feedback.

# 10. Testing Requirements

Testing is mandatory.

No feature is complete without tests.

## 10.1 Unit Tests

For each node:

Mock tool responses

Feed controlled TripState

Assert:

Only allowed state fields changed

Valid JSON output

Correct next_edge

No hallucinated data

## 10.2 Tool Contract Tests

For each tool:

Validate schema enforcement

Validate idempotency handling

Validate error modes

## 10.3 Replay Tests

Create:

tests/replay/

Include:

20 golden path cases

30 edge cases

20 adversarial cases

Replay with:

Mocked tools

Fixed random seed

Assert invariants:

Payment never occurs before verification

Booking IDs only come from tool

Total price equals tool output

No unauthorized state mutation

## 10.4 Regression Suite

Every prompt change must trigger:

Full replay suite

Critic scoring comparison

Token usage comparison

Fail build if:

Task completion rate drops

Hallucination rate increases

Critic risk score worsens

Tool call count increases unexpectedly

## 10.5 Invariant Tests

Implement invariant checks:

State schema integrity
Booking only after payment success
No negative pricing
No missing cancellation policy before payment

# 11. Observability

Log:

Prompt version

Model version

Tool inputs/outputs

State diff

Node latency

Token usage

Provide replayable execution traces.

# 12. CI Requirements

CI must:

Run unit tests

Run replay tests

Run regression comparison

Fail on invariant violation

Output diff reports

# 13. Non-Goals

No UI

No real payment integration (mock)

No external API keys in repo

No free-form autonomous loops

# 14. Deliverables
The repository must include:

Working LangGraph implementation

All nodes implemented

RAG integration

Critic agent

70+ total test scenarios

Replay engine

Regression reporting

Clear README

# 15. Quality Bar

This is a transactional system.

Correctness > creativity.

Determinism > autonomy.

Testing coverage must exceed 80% of graph paths.