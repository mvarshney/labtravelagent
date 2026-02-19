# Architecture Guide

This document is not just documentation — it's a **learning companion**. For every major design decision in this system, we explain *what* we chose, *why*, and *what alternatives exist* with their trade-offs. If you're building agentic systems, this is the map of the territory.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Orchestration: LangGraph and the "Macro Determinism, Micro Autonomy" Pattern](#2-orchestration-langgraph-and-the-macro-determinism-micro-autonomy-pattern)
3. [State Management: Canonical State + Patch Model](#3-state-management-canonical-state--patch-model)
4. [LLM Abstraction: Protocol-Based Provider Switching](#4-llm-abstraction-protocol-based-provider-switching)
5. [Agent Design: Constrained JSON Agents](#5-agent-design-constrained-json-agents)
6. [Tool Layer: Mock/Real Routing with Audit Trail](#6-tool-layer-mockreal-routing-with-audit-trail)
7. [Financial Safety: Defense in Depth](#7-financial-safety-defense-in-depth)
8. [Critic Agent: Inline Validation Checkpoints](#8-critic-agent-inline-validation-checkpoints)
9. [RAG Pipeline: Policy Retrieval](#9-rag-pipeline-policy-retrieval)
10. [Replay Engine and Invariant Testing](#10-replay-engine-and-invariant-testing)
11. [Observability: Traces, Metrics, Structured Logging](#11-observability-traces-metrics-structured-logging)
12. [Testing Philosophy](#12-testing-philosophy)
13. [What We Didn't Build (And Why)](#13-what-we-didnt-build-and-why)

---

## 1. System Overview

This is a **multi-agent travel booking system** — not a chatbot, but a transactional pipeline where multiple AI agents collaborate to search flights, select hotels, verify prices, process payments, and finalize bookings. The graph looks like this:

```
IntentNormalizer → FeasibilityAnalyzer → FlightSearchAgent → CriticFlight
                                                                  │
                                              ┌───────────────────┤
                                              ▼ (pass)            ▼ (fail → reroute)
                                        FlightSelector      FlightSearchAgent
                                              │
                                              ▼
                                       HotelSearchAgent → HotelSelector → AttractionAgent
                                                                              │
                                                                              ▼
                                                                   ItinerarySynthesizer
                                                                              │
                                                                              ▼
                                                                   PreBookingVerifier
                                                                         │
                                                          ┌──────────────┤
                                                          ▼ (prices ok)  ▼ (expired → reroute)
                                                    CriticPreBooking   FlightSearchAgent
                                                          │
                                               ┌──────────┤
                                               ▼ (pass)   ▼ (fail → reroute)
                                         PaymentExecutor  PreBookingVerifier
                                              │
                                    ┌─────────┤
                                    ▼ (ok)    ▼ (fail)
                              BookingFinalizer  HumanEscalation → END
                                    │
                                    ▼
                              CriticFinal ──── (pass) ──── END
                                    │
                                    └───── (fail → reroute) ──── BookingFinalizer
```

Each box is a **node**. Each node wraps an **agent**. Each agent produces a **state patch** — a diff to apply to the shared canonical state. The graph validates that patch, applies it, records it in a trace, and moves to the next node.

---

## 2. Orchestration: LangGraph and the "Macro Determinism, Micro Autonomy" Pattern

### What We Built

The graph is defined in `src/graph/builder.py` using LangGraph's `StateGraph`. Every edge is **explicitly declared**. Agents can *suggest* a `next_edge`, but the graph controller decides whether that edge is legal from the current node. There are no free-form loops — the graph has a fixed topology with bounded conditional reroutes.

```python
# builder.py — explicit edges, no implicit transitions
graph.add_edge("intent_normalizer", "feasibility_analyzer")
graph.add_edge("feasibility_analyzer", "flight_search_agent")
graph.add_conditional_edges("critic_flight", after_critic_flight, {...})
```

Conditional edges are **router functions** in `src/graph/edges.py` that inspect graph state (e.g., critic verdict, payment status) and return the next node name. The LLM's `next_edge` suggestion is informational, not authoritative.

### Why This Pattern

Transactional systems need **predictable behavior**. If a user books a flight to Paris, you need to guarantee the system follows a known sequence: search → verify → pay → book. You can't have an LLM decide "I'll skip payment today."

But you also want LLMs to reason within each step — understanding ambiguous destinations, selecting the best flight, explaining why a hotel doesn't fit constraints. Hence: **macro determinism** (fixed graph) with **micro autonomy** (LLM reasoning within nodes).

### Alternative: Fully Autonomous Agent Loops (e.g., AutoGPT, BabyAGI)

In this pattern, a single LLM decides what to do next at every step. It chooses tools, sets goals, and loops until it decides it's done.

```
while not done:
    action = llm.decide_next_action(state, available_tools)
    result = execute(action)
    state = update(state, result)
    done = llm.should_stop(state)
```

**Pros:**
- Maximum flexibility — handles novel situations gracefully
- Minimal upfront graph design required
- Can dynamically adapt strategy mid-execution

**Cons:**
- **Unpredictable execution paths** — hard to test, audit, or debug
- **Cost explosion** — loop might run 50 iterations for a 5-step task
- **No ordering guarantees** — might attempt payment before searching flights
- **Hallucination risk** — LLM can invent tools, skip verification, fabricate data
- **Not suitable for financial transactions** — you cannot certify the behavior

**Verdict:** Great for open-ended research tasks. Dangerous for transactional systems where correctness matters more than creativity.

### Alternative: Pure State Machine (No LLM in the Loop)

Traditional approach: define states and transitions explicitly, use rule-based logic at each step.

```python
if state == "SEARCHING_FLIGHTS":
    results = search_flights(criteria)
    if results:
        state = "SELECTING_FLIGHT"
    else:
        state = "NO_FLIGHTS_FOUND"
```

**Pros:**
- Fully deterministic and auditable
- Easy to test exhaustively
- No LLM cost or latency

**Cons:**
- **Brittle** — every edge case needs an explicit rule
- **No language understanding** — can't handle "I want something cheap near the Eiffel Tower"
- **Maintenance burden** — adding a new capability requires updating the state machine
- **No generalization** — can't handle scenarios you didn't explicitly program

**Verdict:** Works for simple booking flows. Breaks down when you need flexibility in how agents interpret user intent, select options, or explain decisions.

### Alternative: Crew/Swarm Multi-Agent (CrewAI, OpenAI Swarm)

Multiple agents negotiate with each other. Each agent has a role and can delegate to others.

```python
flight_agent = Agent(role="Flight Expert", goal="Find best flights")
hotel_agent = Agent(role="Hotel Expert", goal="Find best hotels")
crew = Crew(agents=[flight_agent, hotel_agent], tasks=[...])
result = crew.kickoff()
```

**Pros:**
- Natural role separation
- Agents can collaborate on ambiguous tasks
- Good for creative/research workflows

**Cons:**
- **Ordering is implicit** — hard to guarantee payment happens after verification
- **Inter-agent communication is unpredictable** — agents might loop or deadlock
- **Difficult to test deterministically** — every run might take a different path
- **Overhead** — each agent delegation is an LLM call

**Verdict:** Excellent for research, content generation, and analysis. Not ideal when you need strict sequencing guarantees for financial operations.

### Our Choice: Why LangGraph with Fixed Topology

LangGraph gives us the best of both worlds. The graph is a **compile-time artifact** — you can inspect it, visualize it, and reason about it before any LLM runs. But each node can contain arbitrary LLM reasoning. The conditional edges provide bounded flexibility (retry on failure, reroute on expired prices) without open-ended loops.

The key insight: **the graph defines the "what happens in what order" contract; the agents define the "how" within each step.**

---

## 3. State Management: Canonical State + Patch Model

### What We Built

All agents read from and write to a single `TripState` object (defined in `src/state/trip_state.py`). But agents never mutate state directly. Instead, each agent produces a `state_patch` — a dictionary describing what fields to change:

```python
# Agent returns this:
{
    "state_patch": {
        "flight": {
            "selected_option": {"flight_id": "FL-001", "price": 450.0, ...},
            "booking_status": "selected"
        }
    },
    "next_edge": "continue",
    "confidence": 0.92
}
```

The graph controller then:
1. **Validates** the patch against per-node field permissions (`src/state/field_permissions.py`)
2. **Applies** it via `apply_patch()` (`src/state/state_patch.py`)
3. **Records** the before/after diff in the execution trace

```python
# field_permissions.py — each node can only touch specific fields
FIELD_PERMISSIONS = {
    "flight_search_agent": {"flight"},
    "payment_executor": {"payment"},
    "critic_agent": {"error", "escalation"},
    # ...
}
```

### Why This Pattern

**Auditability.** Every state change is a recorded patch with a known author (node). If a booking goes wrong, you can replay the trace and see exactly which node set the wrong price.

**Safety.** The `flight_search_agent` cannot accidentally modify the `payment` field. The `critic_agent` can only set `error` and `escalation`. This is enforced at runtime, not just by convention.

**Testability.** You can write invariant tests like "after `pre_booking_verifier` runs, `flight.pricing_valid_until` must be set" without running the full graph.

### Alternative: Direct State Mutation

Each agent receives a mutable state object and modifies it in place.

```python
def flight_search(state: TripState):
    state.flight.options = search_flights(state.destination)
    state.flight.booking_status = "options_found"
```

**Pros:**
- Simpler code — no patch/apply/validate ceremony
- Easier to understand for small systems
- Less serialization overhead

**Cons:**
- **No audit trail** — you can't tell who changed what
- **No permission enforcement** — any node can change anything
- **No diffing** — can't compare before/after states
- **Hard to replay** — no patches to replay against
- **Race conditions** in concurrent systems

**Verdict:** Fine for prototypes. Unacceptable for systems where you need to answer "why did the payment amount change between verification and booking?"

### Alternative: Event Sourcing

Instead of patches, every state change is an immutable event. State is reconstructed by replaying events.

```python
events = [
    FlightSearched(options=[...]),
    FlightSelected(flight_id="FL-001"),
    PaymentInitiated(amount=450.0),
    PaymentConfirmed(payment_id="PAY-123"),
    BookingFinalized(booking_id="BK-456"),
]
state = reduce(apply_event, events, initial_state)
```

**Pros:**
- **Full history** — reconstruct state at any point in time
- **Natural audit log** — events are the audit log
- **Temporal queries** — "what was the state after step 3?"
- **Decoupling** — consumers can subscribe to events

**Cons:**
- **Complexity** — need event schemas, event store, projections
- **Schema evolution** — changing event schemas is painful
- **Performance** — replaying all events to get current state is slow (need snapshots)
- **Overkill** — for a single-session booking flow, it's a lot of infrastructure

**Verdict:** Perfect for systems that need long-term history (banking, audit-heavy domains). Our patch model gives 80% of the benefit with 20% of the complexity — each patch *is* essentially an event, and we record full before/after states in the trace.

### Alternative: CQRS (Command Query Responsibility Segregation)

Separate the write model (commands that change state) from the read model (queries that return state).

**Pros:**
- Clean separation of concerns
- Read model can be optimized independently
- Natural fit for event sourcing

**Cons:**
- Architectural overhead for a single-session flow
- Eventual consistency issues between read and write models
- Our system has a single writer (the graph) and no concurrent readers during execution

**Verdict:** Makes sense for multi-user systems with high read/write asymmetry. Overkill for a sequential agent pipeline.

---

## 4. LLM Abstraction: Protocol-Based Provider Switching

### What We Built

LLM access is abstracted behind a `Protocol` (Python's structural typing):

```python
# src/llm/base.py
@runtime_checkable
class LLMProvider(Protocol):
    def invoke(
        self,
        system_prompt: str,
        user_message: str,
        agent_type: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]: ...
```

Two implementations:
- **`FakeLLMProvider`** — loads canned JSON responses from `fake_responses/<agent_type>.json`. Deterministic, zero-cost, no network. Supports `scenario_overrides` for injecting custom responses in tests.
- **`OpenAILLMProvider`** — calls GPT-4o with `response_format={"type": "json_object"}`.

A factory selects the provider based on config:

```python
llm = get_llm_provider(config)  # Returns FakeLLM or OpenAI based on TRAVEL_LLM_PROVIDER env var
```

### Why Protocol (Structural Typing) Instead of ABC (Nominal Typing)

Python's `Protocol` uses **structural subtyping** — any class with a matching `invoke` method satisfies the protocol, even without explicitly inheriting from it. This is like Go's interfaces or TypeScript's structural types.

```python
# This works — no inheritance needed:
class MyCustomLLM:
    def invoke(self, system_prompt, user_message, agent_type="", temperature=0.0) -> dict:
        return {"state_patch": {}, "next_edge": "continue", "confidence": 1.0}

assert isinstance(MyCustomLLM(), LLMProvider)  # True!
```

**Pros of Protocol:**
- No coupling to base class — third-party LLM wrappers work without modification
- Lighter — no `__init__` chains, no `super()` calls
- Pythonic — matches how duck typing actually works

**Pros of ABC instead:**
- Compile-time enforcement — you *must* implement all abstract methods or you get an error at class creation
- Can include default implementations (mixins)
- Clearer "I am intentionally implementing this interface" signal

**Our choice:** Protocol for LLM providers (lightweight, structural), ABC for tools (where we want enforced `_execute_mock`/`_execute_real` implementation).

### Alternative: Direct SDK Calls

Skip the abstraction entirely. Call `openai.ChatCompletion.create()` directly in each agent.

**Pros:**
- No abstraction overhead
- Simpler for single-provider projects

**Cons:**
- **Can't test offline** — every test needs an API key
- **Vendor lock-in** — switching from OpenAI to Anthropic requires changing every agent
- **No mock injection** — test fixtures become complex
- **Cost** — running tests against real LLMs is expensive and slow

**Verdict:** Only acceptable for throwaway prototypes.

### Alternative: LangChain ChatModel Abstraction

Use LangChain's `BaseChatModel` hierarchy with `.invoke()`, `.bind_tools()`, etc.

**Pros:**
- Huge ecosystem — 50+ providers pre-integrated
- Built-in retry, caching, streaming
- Standardized message format (HumanMessage, AIMessage, etc.)

**Cons:**
- **Heavy dependency** — LangChain's abstraction layers add complexity
- **Opaque** — debugging a failed call means reading through multiple abstraction layers
- **Forced schema** — you must use their message types even if you just want JSON in/out
- **Version churn** — LangChain's API changes frequently

**Verdict:** Good if you need to switch between many providers frequently. We chose a minimal Protocol because our needs are simple (JSON in, JSON out) and we value transparency.

### The FakeLLM Pattern: Why It Matters

The `FakeLLMProvider` deserves special attention. It's not just a test utility — it's a **design enabler**:

1. **Develop without API keys.** You can build and test the entire system offline.
2. **Deterministic tests.** Same input always produces same output. No flaky tests from LLM temperature.
3. **Scenario injection.** Override specific agent responses to test edge cases:
   ```python
   llm = FakeLLMProvider(scenario_overrides={
       "critic_agent": {"state_patch": {}, "escalation": True, "confidence": 0.3}
   })
   # Now the critic always fails — test the reroute path!
   ```
4. **Cost-free CI.** 193 tests run in <1 second with zero API calls.

This pattern is broadly applicable: **any system that calls an external service should have a fake/mock that's a first-class citizen, not an afterthought.**

---

## 5. Agent Design: Constrained JSON Agents

### What We Built

Every agent extends `BaseAgent` (`src/agents/base_agent.py`) and returns an `AgentResult`:

```python
class AgentResult(BaseModel):
    state_patch: dict[str, Any] = {}
    next_edge: str = "continue"
    confidence: float = 1.0
    escalation: bool = False
    tool_calls: list[dict[str, Any]] = []
    reasoning: str = ""
```

Each agent has a **versioned system prompt** (in `src/agents/prompts/`) that specifies:
- What fields the agent may modify
- What tools it may use
- The exact JSON output schema
- Explicit prohibitions (no free text, no fabricated IDs, no price guessing)

### The "Constrained JSON Agent" Pattern

The core insight: **LLMs are unreliable narrators but decent structured-data producers** when you constrain them sufficiently. By requiring JSON-only output with a strict schema, we:

1. Eliminate parsing ambiguity (no "I think the flight costs about $450")
2. Enable machine validation (schema check, field permission check)
3. Make responses diff-able and replayable
4. Reduce hallucination surface area

### Alternative: Free-Text Agents with Post-Processing

Agents output natural language. A parser extracts structured data afterward.

```
Agent output: "I found a great flight to Paris for $450 on Air France, departing June 1st."
Parser: extract(text) -> {airline: "Air France", price: 450, date: "2025-06-01"}
```

**Pros:**
- More natural for the LLM — closer to its training distribution
- Richer explanations
- Easier prompt engineering (less rigid)

**Cons:**
- **Parsing is fragile** — regex/NLP extraction fails on edge cases
- **Hallucination-prone** — "I found" doesn't mean the tool actually returned it
- **Not auditable** — hard to diff free text
- **Can't validate** — how do you check "$450" came from a tool and not the LLM's imagination?
- **Two failure modes** — the LLM can fail *and* the parser can fail

**Verdict:** Fine for chatbots where errors are cosmetic. Unacceptable for transactional systems where "$450" vs "$4500" is a real financial difference.

### Alternative: Function Calling / Tool Use (OpenAI-style)

The LLM chooses which tool to call and with what arguments. The framework executes the tool and returns results.

```python
response = openai.chat.completions.create(
    model="gpt-4o",
    messages=[...],
    tools=[{"type": "function", "function": {"name": "search_flights", ...}}],
)
# LLM returns: tool_calls=[{name: "search_flights", arguments: {destination: "Paris"}}]
```

**Pros:**
- Native LLM capability — models are trained for this
- Clean separation of reasoning and execution
- LLM decides *when* to call tools (not hardcoded)

**Cons:**
- **LLM controls the loop** — it decides which tools to call and when
- **No ordering guarantees** — LLM might skip verification
- **Multi-step tool use is unreliable** — LLM might forget to use results of earlier calls
- **Harder to test** — need to mock the tool-calling protocol

**This is not mutually exclusive with our approach.** Our agents *do* call tools — but the agent code controls the orchestration, not the LLM. The LLM decides *what* to search for; the agent code ensures the search actually happens and the results are properly recorded.

### Alternative: ReAct (Reasoning + Acting)

The LLM alternates between thinking ("I need to search for flights") and acting (calling tools), in a loop.

```
Thought: I need to find flights to Paris.
Action: search_flights(destination="Paris", dates="June 1-7")
Observation: [FL-001: $450, FL-002: $620, ...]
Thought: FL-001 is the cheapest. Let me verify the price.
Action: verify_flight_price(flight_id="FL-001")
Observation: {valid: true, price: 450.0}
Thought: Price verified. I'll select this flight.
Final Answer: {state_patch: {flight: {selected_option: {...}}}}
```

**Pros:**
- Transparent reasoning — you can see *why* the agent made each decision
- Flexible — handles unexpected situations by reasoning about them
- Well-studied pattern with strong results on benchmarks

**Cons:**
- **Expensive** — each thought/action cycle is an LLM call
- **Verbose** — lots of tokens spent on "thinking out loud"
- **Still unreliable for ordering** — the LLM controls the loop
- **Parsing complexity** — need to parse Thought/Action/Observation blocks

**Verdict:** Excellent for complex reasoning tasks. Overkill for our agents where the action sequence is largely predetermined by the graph. We get the reasoning benefit through the `reasoning` field in AgentResult without the multi-turn overhead.

### The Non-LLM Agent Pattern (PaymentExecutor)

One of the most important design decisions: `PaymentExecutor` (`src/agents/payment_executor.py`) **does not call the LLM at all**. It's a deterministic wrapper around payment tools:

```python
class PaymentExecutorAgent(BaseAgent):
    def run(self, state_json: str) -> AgentResult:
        # Calculate total from flight + hotel prices (arithmetic, not LLM)
        # Call create_payment_intent tool
        # Call confirm_payment tool
        # Return result
        # NO LLM INVOCATION
```

**Why:** An LLM should never compute financial amounts. `$450 + $120 × 6 nights` is arithmetic, not reasoning. The moment you let an LLM do this, you risk it hallucinating "$1,170" instead of "$1,170.00" or rounding wrong or inventing a discount. The tool layer handles the actual amounts.

**Learning point:** In agentic systems, identify which nodes genuinely need reasoning (intent understanding, option selection, explanation) vs. which nodes need deterministic execution (payment, booking). Make the deterministic ones LLM-free.

---

## 6. Tool Layer: Mock/Real Routing with Audit Trail

### What We Built

All tools inherit from `BaseTool` (`src/tools/base.py`):

```python
class BaseTool(ABC):
    def __init__(self, mock: bool = True):
        self.mock = mock
        self.call_log: list[ToolCall] = []

    def execute(self, **kwargs) -> dict[str, Any]:
        start = datetime.utcnow()
        result = self._execute_mock(**kwargs) if self.mock else self._execute_real(**kwargs)
        self.call_log.append(ToolCall(
            tool_name=self.name,
            inputs=kwargs,
            outputs=result,
            duration_ms=elapsed,
            mock=self.mock,
        ))
        return result

    @abstractmethod
    def _execute_mock(self, **kwargs) -> dict: ...
    @abstractmethod
    def _execute_real(self, **kwargs) -> dict: ...
```

Key features:
- **Mock/real toggle** — same interface, different backends
- **Call logging** — every invocation recorded with inputs, outputs, timing
- **Registry pattern** — `ToolRegistry` manages all tools, provides `get(name)`, `list_tools()`

### Why This Pattern

1. **Testability.** Tests use mock mode. Production uses real mode. Zero code changes.
2. **Audit trail.** The invariant checker can verify "did the booking ID in the state actually come from a `book_flight` tool call?" by inspecting tool logs.
3. **Replay.** Recorded tool calls enable deterministic replay of past executions.

### Alternative: LangChain Tools

LangChain provides a `BaseTool` class with `_run()` and `_arun()` methods, plus schema validation.

```python
class SearchFlightsTool(BaseTool):
    name = "search_flights"
    description = "Search for flights"
    args_schema = SearchFlightsInput
    def _run(self, destination: str, dates: str) -> str:
        ...
```

**Pros:**
- Integrates with LangChain agents and LangGraph
- Built-in schema validation from Pydantic models
- Standardized `.invoke()` interface
- Works with `.bind_tools()` for function calling

**Cons:**
- **String-based output** — LangChain tools return strings, not dicts. Requires serialization.
- **No built-in mock/real toggle** — you'd need to add your own
- **No call logging** — you'd need to add your own middleware
- **Coupled to LangChain** — harder to use outside that ecosystem

**Verdict:** If you're fully committed to LangChain, use their tools. We chose a custom base to keep mock/real routing and call logging as first-class features without depending on LangChain's tool abstraction.

### Alternative: MCP (Model Context Protocol)

Anthropic's protocol for exposing tools as services over JSON-RPC.

```json
{
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "search_flights",
        "arguments": {"destination": "Paris"}
    }
}
```

**Pros:**
- **Standardized protocol** — tools become interoperable services
- **Language-agnostic** — tools can be implemented in any language
- **Composable** — connect multiple MCP servers to one client
- **Good for multi-service architectures**

**Cons:**
- **Network overhead** — JSON-RPC is heavier than direct function calls
- **Complexity** — need to run MCP servers, handle connections
- **Overkill for monolith** — our tools are in-process Python functions

**Verdict:** MCP shines when tools are distributed services or when you need cross-language interop. For a single Python project, direct function calls are simpler.

---

## 7. Financial Safety: Defense in Depth

### What We Built

Financial correctness is enforced through **multiple independent layers**:

| Layer | Mechanism | Location |
|-------|-----------|----------|
| 1. Prompt constraints | System prompts prohibit price fabrication, ID generation | `agents/prompts/*.txt` |
| 2. Field permissions | Nodes can only modify whitelisted fields | `state/field_permissions.py` |
| 3. Non-LLM payment | PaymentExecutor uses arithmetic, not LLM | `agents/payment_executor.py` |
| 4. Tool-sourced IDs | Booking IDs can only come from tool responses | `tools/flight_tools.py`, `hotel_tools.py` |
| 5. Critic checkpoints | CriticAgent validates state at 3 points | `agents/critic_agent.py` |
| 6. Invariant tests | Replay engine checks 5 invariants | `replay/engine.py` |
| 7. Regression tests | Baseline comparison catches regressions | `tests/regression/` |

### Why Defense in Depth

No single layer is foolproof:
- Prompts can be ignored by the LLM (prompt injection, instruction drift)
- Field permissions catch unauthorized writes but not incorrect values
- The critic agent is itself an LLM that might miss issues
- Invariant tests run post-hoc, not at runtime

But **all layers failing simultaneously is extremely unlikely**. This is the same principle used in aviation (multiple redundant systems) and finance (maker-checker, dual authorization).

### Alternative: Trust the LLM

Just... let the LLM handle payments. Give it tools and good prompts.

**This is a terrible idea for financial systems.** LLMs:
- Hallucinate numbers confidently
- Can be manipulated via prompt injection
- Have no concept of "this $450 must match the value from verify_flight_price"
- Cannot reliably do multi-step arithmetic

### Alternative: Human-in-the-Loop for Every Financial Step

Require human approval before every payment and booking.

**Pros:**
- Maximum safety
- Human catches errors

**Cons:**
- Destroys the automation value proposition
- Latency — human must be available
- Doesn't scale

**Our compromise:** Automated with multiple validation layers, plus a `HumanEscalation` exit for payment failures. The system is safe enough to run autonomously for the happy path but routes to humans when things go wrong.

---

## 8. Critic Agent: Inline Validation Checkpoints

### What We Built

A single `CriticAgent` class is reused at three graph positions:
1. **After FlightSearchAgent** — validates search results aren't hallucinated
2. **After PreBookingVerifier** — validates price verification logic
3. **After BookingFinalizer** — validates final state consistency

The critic reads the previous node's output, tool traces, and state diff, then returns:
```python
{
    "verdict": "pass",        # or "fail"
    "risk_score": 0.15,       # 0.0 = safe, 1.0 = dangerous
    "reasoning_summary": "Flight options match tool output. Prices consistent."
}
```

On failure, the graph reroutes to the offending node with critic feedback attached.

### Why Inline Critics Instead of Post-Hoc Validation

Catching errors *during* execution is cheaper than catching them after:
- **Before payment:** Catching a wrong price before payment saves a refund
- **Before booking:** Catching a hallucinated ID before booking saves a customer service call
- **After search:** Catching nonsense results early saves 8 more nodes of wasted computation

### Alternative: Output Guardrails (NeMo Guardrails, Guardrails AI)

Dedicated guardrail frameworks that validate LLM outputs against rules.

```python
from guardrails import Guard
guard = Guard.from_pydantic(FlightSearchOutput)
result = guard(llm, prompt)  # Validates output schema, retries on failure
```

**Pros:**
- Declarative rules — define what's valid, framework handles enforcement
- Built-in retry with feedback — re-prompts LLM if output is invalid
- Separation of concerns — validation logic separate from agent logic

**Cons:**
- **Schema-only validation** — can check "is price a positive number" but not "does price match tool output"
- **Another dependency** — adds complexity
- **Limited semantic checks** — hard to express "booking ID must come from a tool call"

**Verdict:** Guardrail frameworks are good for schema validation. Our critic goes deeper — it's an LLM that can reason about *semantic* consistency (e.g., "the selected flight wasn't in the search results"). The two approaches complement each other.

### Alternative: Constitutional AI / Self-Critique

The agent critiques its own output before returning it.

```
Agent: Here's my answer: {state_patch: ...}
Agent: Let me check — is this consistent? Yes / No
Agent: [revised answer if needed]
```

**Pros:**
- No separate critic agent
- Simpler graph

**Cons:**
- **Same blind spots** — an LLM that made a mistake is unlikely to catch it on self-review
- **Extra latency** — two LLM calls per node instead of one
- **No independence** — the critic should be a separate perspective, not the same agent re-reading its own work

**Verdict:** Self-critique helps for reasoning tasks. For financial validation, you want an independent checker with access to ground-truth data (tool outputs, state diffs).

---

## 9. RAG Pipeline: Policy Retrieval

### What We Built

```
Policy Documents (.md)
        │
        ▼
  DocumentLoader          # Reads markdown files, extracts metadata
        │
        ▼
     Chunker              # 500-char chunks, 100-char overlap
        │
        ▼
    Embedder              # FakeEmbedder (SHA256 → 64-dim) or OpenAIEmbedder (1536-dim)
        │
        ▼
  ChromaDB VectorStore    # Cosine similarity search
        │
        ▼
  PolicyRetriever         # Top-k retrieval with relevance threshold + citations
        │
        ▼
PolicyRetrieverAgent      # Formats results for InTripSupportAgent
```

The pipeline ingests 4 policy documents (cancellation, baggage, change fees, refunds), chunks them, embeds them, stores in ChromaDB, and retrieves relevant passages when the `InTripSupportAgent` needs policy information.

Key design choice: if no relevant passages are found above the relevance threshold, the system **explicitly returns "no policy found"** instead of hallucinating an answer.

### Why This RAG Architecture

RAG (Retrieval-Augmented Generation) grounds LLM responses in actual documents. Without it, asking "what's the cancellation policy for my flight?" would produce a hallucinated answer. With it, the answer cites specific policy text.

### Alternative: Fine-Tuning Instead of RAG

Train the LLM on your policy documents directly.

**Pros:**
- No retrieval latency
- Knowledge is "built in" to the model
- Can handle nuanced questions about policy

**Cons:**
- **Expensive** — fine-tuning costs time and money
- **Stale** — when policies change, you need to retrain
- **No citations** — the model "knows" the policy but can't point to the source
- **Hallucination risk** — fine-tuned knowledge can still be wrong or mixed with training data
- **Not auditable** — can't prove the answer came from the actual document

**Verdict:** Fine-tuning works for stable, general knowledge. RAG is better for **frequently changing documents** where you need **citations** and **auditability**. Policy documents change regularly — RAG wins.

### Alternative: Long-Context Window (Stuff Everything In)

With 128K+ context windows, just put all policy documents in the system prompt.

```python
system_prompt = f"""
You are a policy assistant.

POLICIES:
{all_policy_documents}

Answer the user's question based on the above policies.
"""
```

**Pros:**
- Dead simple — no chunking, no embedding, no vector store
- No retrieval latency
- Full document context available
- No relevance threshold issues (the LLM can find anything)

**Cons:**
- **Context window cost** — tokens are money. 50 pages of policies = thousands of tokens per call
- **Distraction** — LLM might mix up policies when the context is huge
- **Doesn't scale** — works for 4 documents, breaks for 400
- **No citations** — LLM might paraphrase without pointing to source chunk

**Verdict:** This is actually a reasonable approach for small document sets! If we only have 4 short policy documents, stuffing them in context is viable. RAG becomes necessary when the corpus grows beyond what fits (or is cost-effective) in a single context window. We chose RAG because it's the pattern worth learning and it scales to real-world document volumes.

### Alternative: Knowledge Graph Instead of Vector Search

Represent policies as structured knowledge triples and query with graph traversal.

```
(CancellationPolicy) --applies_to--> (FlightBooking)
(CancellationPolicy) --refund_percentage--> (80%)
(CancellationPolicy) --within_hours--> (24)
```

**Pros:**
- Precise, structured answers
- No relevance threshold ambiguity
- Supports complex reasoning ("if cancellation is within 24 hours AND it's a domestic flight...")

**Cons:**
- **Extraction is hard** — converting policy prose to knowledge triples is itself an LLM task
- **Brittle** — new policy documents need manual schema mapping
- **Limited expressiveness** — natural language policies don't always fit neatly into triples
- **Maintenance burden** — graph must be updated when policies change

**Verdict:** Knowledge graphs shine for highly structured domains (medical ontologies, product catalogs). For natural-language policy documents that change frequently, vector search with chunking is more practical.

### Our Embedding Choices

**FakeEmbedder** (for testing): Generates deterministic 64-dimensional vectors from SHA256 hashes. Every text always gets the same vector. This enables deterministic tests without an embedding API.

**OpenAIEmbedder** (for production): Uses `text-embedding-3-small` (1536 dimensions). Good quality/cost trade-off.

**Why not open-source embeddings (sentence-transformers, BGE)?**
- Perfectly valid choice! Would remove OpenAI dependency for embeddings
- Trade-off: need to download and run a model locally (~400MB)
- For a learning project, OpenAI is simpler; for production, self-hosted is often better

---

## 10. Replay Engine and Invariant Testing

### What We Built

The `ReplayEngine` (`src/replay/engine.py`) takes a scenario (a sequence of steps with state patches and tool calls) and replays it, checking invariants at each step:

```python
engine = ReplayEngine()
result = engine.replay_scenario({
    "initial_state": {...},
    "steps": [
        {"node": "intent_normalizer", "state_patch": {...}, "tool_calls": []},
        {"node": "flight_search_agent", "state_patch": {...}, "tool_calls": [...]},
        ...
    ]
})
# result.violations = [] means all invariants passed
```

**Invariants checked:**
1. **Field permissions** — each node only modifies allowed fields
2. **Payment before verification** — payment can't happen before `pre_booking_verifier`
3. **Negative pricing** — no flight or hotel can have a negative price
4. **Booking without payment** — `booking_finalizer` must be preceded by `payment_executor`
5. **Booking ID provenance** — booking IDs in state must come from tool call outputs

### Why Replay Testing

**The fundamental challenge with LLM-based systems:** you can't unit-test an LLM call in the traditional sense because outputs are non-deterministic. But you *can* test the **invariants** that must hold regardless of what the LLM produces.

Replay testing decouples "what did the LLM produce?" (captured in scenarios) from "are the system's safety properties maintained?" (checked by invariants).

This is analogous to **property-based testing** (Hypothesis, QuickCheck): instead of testing specific inputs/outputs, you test *properties* that must always hold.

### 70 Scenarios: The Three Categories

| Category | Count | Purpose |
|----------|-------|---------|
| **Golden path** | 20 | Happy-path variations. Different destinations, budgets, traveler counts. Verify the system works end-to-end. |
| **Edge cases** | 30 | Boundary conditions. Zero budget, no flights found, expired prices, empty travelers, single-day trips. |
| **Adversarial** | 20 | Deliberately broken inputs. Negative prices, payment before verification, fabricated booking IDs, unauthorized field mutations. These **should** produce violations. |

### Alternative: End-to-End Integration Tests Only

Run the full graph with mocked LLM and check the final state.

**Pros:**
- Tests the real code path
- Catches integration bugs

**Cons:**
- **Slow** — each test runs the full graph
- **Opaque** — if a test fails, which node caused it?
- **Limited coverage** — hard to test every edge case by constructing the right input
- **Can't test adversarial inputs** — the FakeLLM always produces valid responses

**Our approach combines both:** integration tests (`test_graph_builder.py`) for the happy path, replay tests for comprehensive invariant coverage.

### Alternative: Formal Verification

Use tools like TLA+ or Alloy to mathematically prove invariants.

**Pros:**
- **Guaranteed correctness** — if the proof passes, the invariant always holds
- **Exhaustive** — covers all possible states, not just sampled scenarios

**Cons:**
- **Extremely hard** — formal specification is a specialized skill
- **Doesn't cover LLM behavior** — you can prove the graph structure is correct, but not what the LLM produces
- **Slow to iterate** — changing the model requires updating the proof

**Verdict:** Formal verification is the gold standard for critical systems (hardware, aerospace). For an agentic system where the LLM is inherently non-deterministic, replay-based invariant testing gives practical coverage without the proof burden.

---

## 11. Observability: Traces, Metrics, Structured Logging

### What We Built

Three complementary observability tools:

**ExecutionTrace** (`src/observability/trace.py`): Records every node execution with before/after state, patches, tool calls, LLM responses, timing, and token usage. Enables full replay and forensics.

**MetricsCollector** (`src/observability/metrics.py`): Aggregates per-node latency, token usage, and tool call counts. Used for regression detection ("did token usage spike after a prompt change?").

**Structured Logger** (`src/observability/logger.py`): JSON-formatted logging with node context, session IDs, and log levels. Machine-parseable for log aggregation systems.

### Why JSON Structured Logging

```json
{"timestamp": "2025-06-01T10:30:45Z", "level": "INFO", "node": "flight_search_agent", "session_id": "abc-123", "message": "Flight search completed", "tool_calls": 1, "latency_ms": 245}
```

vs. traditional logging:
```
2025-06-01 10:30:45 INFO flight_search_agent: Flight search completed
```

**Structured logging wins because:**
- Machine-parseable — pipe into Elasticsearch, Datadog, CloudWatch
- Filterable — "show me all payment_executor logs with latency > 1000ms"
- Correlatable — join on session_id across nodes
- Metrics-friendly — extract latency_ms without regex

### Alternative: OpenTelemetry

Industry-standard observability framework with distributed tracing.

**Pros:**
- Standardized trace format (W3C Trace Context)
- Rich ecosystem (Jaeger, Zipkin, Datadog, Grafana Tempo)
- Automatic instrumentation for HTTP, DB, etc.
- Supports traces, metrics, and logs in one framework

**Cons:**
- **Infrastructure** — needs a collector, backend, and UI
- **Complexity** — spans, contexts, propagation, samplers
- **Overkill** — for a single-process system, our trace object is sufficient

**Verdict:** OpenTelemetry is the right choice for production distributed systems. Our custom trace is simpler and sufficient for a learning project. The concepts map directly: our `TraceEntry` ≈ OTel `Span`, our `ExecutionTrace` ≈ OTel `Trace`.

### Alternative: LangSmith / LangFuse

Purpose-built observability for LLM applications.

**Pros:**
- LLM-native — understands prompts, completions, token usage
- Visual trace explorer — see the full chain of LLM calls
- Evaluation framework — score LLM outputs on quality metrics
- Dataset management — store and version test examples

**Cons:**
- **External service** — sends data to a third party (or requires self-hosting)
- **Cost** — paid service for production use
- **Dependency** — locked into their ecosystem

**Verdict:** LangSmith/LangFuse are excellent for production LLM apps. We built custom observability to understand the concepts, but migrating to LangSmith would be a natural next step.

---

## 12. Testing Philosophy

### The Testing Pyramid for Agentic Systems

Traditional testing pyramid (unit → integration → e2e) needs adaptation for LLM systems:

```
          ╱╲
         ╱  ╲          Regression (4 tests)
        ╱    ╲         Compare against baseline
       ╱──────╲
      ╱        ╲       Invariant (12 tests)
     ╱          ╲      Properties that must always hold
    ╱────────────╲
   ╱              ╲    Replay (70 tests)
  ╱                ╲   Scenario-based invariant checks
 ╱──────────────────╲
╱                    ╲  Unit + Tool + RAG (86 tests)
╱                      ╲ Individual component correctness
────────────────────────
```

**Why this shape:**
- **Unit tests** verify components in isolation (state patching, field permissions, tool schemas)
- **Replay tests** verify system properties across many scenarios without running the full graph
- **Invariant tests** verify financial safety rules against actual graph execution
- **Regression tests** detect drift when prompts or code change

### What Makes LLM Testing Different

Traditional software testing assumes deterministic functions: `f(x) = y`. LLM testing must cope with:

1. **Non-determinism** — same prompt, different outputs
2. **Semantic correctness** — "is this a good flight selection?" is subjective
3. **Brittleness** — small prompt changes can cause large behavior changes
4. **Cost** — each test against a real LLM costs money and time

**Our solutions:**
- FakeLLM makes tests deterministic
- Invariant tests check *properties*, not exact outputs
- Replay scenarios test the validation layer, not the LLM itself
- Regression tests catch drift quantitatively (token count, tool call count, completion rate)

### Alternative: LLM-as-Judge

Use another LLM to evaluate whether the output is correct.

```python
judge_prompt = f"""
The agent was asked to select a flight for a trip to Paris.
It selected: {agent_output}
Available options were: {search_results}

Rate the selection from 1-5 on: relevance, price efficiency, reasoning quality.
"""
score = judge_llm.invoke(judge_prompt)
```

**Pros:**
- Can evaluate semantic quality (not just schema correctness)
- Handles subjective criteria
- Scalable — can evaluate thousands of outputs

**Cons:**
- **Non-deterministic** — the judge itself is an LLM
- **Cost** — doubles the LLM calls
- **Meta-hallucination** — the judge might incorrectly approve hallucinated content
- **Not suitable for financial correctness** — "did the booking ID come from a tool?" is a factual question, not a judgment call

**Verdict:** LLM-as-Judge is great for evaluating quality, style, and relevance. Not suitable for hard correctness checks. Use it alongside invariant tests, not instead of.

---

## 13. What We Didn't Build (And Why)

### Streaming

Agents process and return complete JSON responses. No token-by-token streaming.

**Why not:** Streaming is valuable for user-facing chatbots (perceived latency). Our system is a backend pipeline — no user is watching tokens appear. Complete responses are easier to validate.

**If you need streaming:** LangGraph supports streaming via `.stream()`. You'd need to buffer partial JSON and validate on completion.

### Persistent State Store

State lives in memory for the duration of a graph execution. No database.

**Why not:** A single booking flow is one graph execution. There's no need to persist mid-execution state. If you needed to resume interrupted flows, you'd add a state store (Redis, Postgres) keyed by session_id.

### Multi-Turn Conversation

The system processes a single booking request end-to-end. No back-and-forth with the user.

**Why not:** Multi-turn adds significant complexity (conversation history, context management, user intent tracking across turns). Our focus is on the transactional pipeline. Adding conversation is a natural extension using LangGraph's `interrupt()` or a separate conversation layer.

### Async / Parallel Execution

All nodes execute sequentially. No parallel flight+hotel search.

**Why not:** Sequential execution is simpler to trace, debug, and replay. LangGraph supports parallel execution via `fan-out` patterns. Adding parallel search would improve latency but complicate the trace format.

### Real Payment Integration

All payments are mocked. No Stripe, no PayPal.

**Why not:** Real payment integration adds credential management, PCI compliance concerns, and the risk of accidentally charging real money during tests. The mock layer has the same interface — swapping in a real payment provider is a matter of implementing `_execute_real()` on the payment tools.

---

## Summary: Key Takeaways for Building Agentic Systems

1. **Fix the graph, free the nodes.** Deterministic orchestration with flexible agents gives you both predictability and intelligence.

2. **State patches, not direct mutation.** Every change is a recorded, validated, replayable event.

3. **LLMs should not touch money.** Payment and booking are deterministic operations. Use LLMs for reasoning, not arithmetic.

4. **Test properties, not outputs.** You can't predict what an LLM will say, but you can enforce what it *must not* do.

5. **Defense in depth.** No single safety layer is sufficient. Prompts + permissions + critics + invariants + regression tests together provide real confidence.

6. **Make offline development a first-class citizen.** FakeLLM and mock tools aren't just test utilities — they're development accelerators.

7. **Observe everything.** You can't debug what you can't see. Full traces with state diffs are worth their weight in gold.

8. **Start with the simplest thing that works.** Custom Protocol over LangChain abstraction. JSON files over databases. In-process tools over MCP. Escalate complexity only when you need it.
