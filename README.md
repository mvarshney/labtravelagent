# Agentic Travel Booking System

A production-grade, multi-agent travel booking system built with **LangGraph** for orchestration, **Pydantic** for state management, and **ChromaDB** for RAG-powered policy retrieval.

This is not a chatbot. It is an **agentic transactional system** with financial correctness guarantees, deterministic replay, and 193 automated tests at 90% code coverage.

## Architecture

```
User Request
     |
     v
IntentNormalizer --> FeasibilityAnalyzer --> FlightSearchAgent --> [Critic] --> FlightSelector
                                                                                    |
     ,--------------------------------------------------------------------------'
     v
HotelSearchAgent --> HotelSelector --> AttractionAgent --> ItinerarySynthesizer
                                                                    |
     ,--------------------------------------------------------------'
     v
PreBookingVerifier --> [Critic] --> PaymentExecutor --> BookingFinalizer --> [Critic] --> END
```

**14 nodes** in the graph. The **CriticAgent** runs at 3 checkpoints (after flight search, before payment, after booking) and can reroute the graph if it detects issues.

**Key design principles:**
- Macro determinism, micro autonomy (graph structure is fixed, LLM reasoning within nodes)
- LLMs produce `state_patch` dicts, never mutate state directly
- Every node has explicit field permissions (enforced at runtime)
- PaymentExecutor is non-LLM (purely deterministic)
- Booking IDs only come from tool responses, never from LLMs

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
# Clone and enter directory
cd labtravelagent

# Create venv and install
python3 -m venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Copy environment config
cp .env.example .env
```

### Run All Tests

```bash
# Full suite (193 tests)
pytest tests/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=term-missing

# Specific test suites
pytest tests/unit/ -v              # State, agents, graph
pytest tests/tools/ -v             # Tool contract tests
pytest tests/rag/ -v               # RAG pipeline
pytest tests/invariants/ -v        # Financial safety invariants
pytest tests/replay/ -v            # 70 replay scenarios
pytest tests/regression/ -v        # Regression vs baseline
```

### Run the Graph Programmatically

```python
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
```

## Configuration

All config is via environment variables (prefix `TRAVEL_`):

| Variable | Default | Description |
|----------|---------|-------------|
| `TRAVEL_LLM_PROVIDER` | `fake` | `fake` for testing, `openai` for real GPT-4 |
| `TRAVEL_OPENAI_API_KEY` | - | Required if using `openai` provider |
| `TRAVEL_OPENAI_MODEL` | `gpt-4o` | OpenAI model to use |
| `TRAVEL_MOCK_TOOLS` | `true` | Use mock tool implementations |
| `TRAVEL_EMBEDDING_PROVIDER` | `fake` | `fake` for testing, `openai` for real embeddings |
| `TRAVEL_CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB storage path |
| `TRAVEL_LOG_LEVEL` | `INFO` | Logging level |
| `TRAVEL_LOG_JSON` | `true` | JSON-formatted logs |

---

## Experiments: Playing With the System

This system is designed to be poked, prodded, and broken. Here are experiments you can run to understand how it behaves under stress.

### Experiment 1: Inject a Failed Critic

Make the CriticAgent reject the flight search results and watch the graph reroute.

```python
from src.llm.fake_provider import FakeLLMProvider
from src.tools.registry import ToolRegistry
from src.graph.builder import build_travel_graph
from src.state.trip_state import TripState, TravelDates, Traveler
from datetime import date

# Override critic to FAIL
llm = FakeLLMProvider(scenario_overrides={
    "critic_agent": {
        "state_patch": {},
        "verdict": "fail",
        "risk_score": 0.9,
        "reasoning_summary": "Flight prices look suspicious",
        "rerun_node": "flight_search_agent",
        "next_edge": "flight_search_agent",
        "confidence": 0.1,
        "escalation": True,
    }
})
tools = ToolRegistry(mock=True)
graph = build_travel_graph(llm, tools)

trip = TripState(
    user_id="user-1", destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)], budget=3000.0,
)

# This will loop: flight_search -> critic(fail) -> flight_search -> critic(fail) -> ...
# LangGraph has a recursion limit (default 25) that will stop it
try:
    result = graph.invoke({
        "trip_state": trip.model_dump(mode="json"),
        "current_node": "", "previous_node": "",
        "execution_trace": [], "critic_result": {},
        "error": "", "done": False,
    })
except Exception as e:
    print(f"Graph stopped with: {type(e).__name__}: {e}")
    # Expected: GraphRecursionError - the critic keeps failing
```

**What you learn:** The graph has bounded loops. The critic can reroute, but LangGraph's recursion limit prevents infinite loops.

### Experiment 2: Tool Returns Invalid Data

Override a tool to return garbage and see what happens.

```python
from src.tools.flight_tools import SearchFlightsTool

class BrokenFlightSearch(SearchFlightsTool):
    def _execute_mock(self, **kwargs):
        return {"flights": "not_a_list", "count": -1}  # Invalid!

# Swap into registry
tools = ToolRegistry(mock=True)
tools._tools["search_flights"] = BrokenFlightSearch(mock=True)

llm = FakeLLMProvider()
graph = build_travel_graph(llm, tools)

trip = TripState(
    user_id="user-1", destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)], budget=3000.0,
)

try:
    result = graph.invoke({
        "trip_state": trip.model_dump(mode="json"),
        "current_node": "", "previous_node": "",
        "execution_trace": [], "critic_result": {},
        "error": "", "done": False,
    })
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
    # Pydantic validation will reject the invalid flight options
```

**What you learn:** Pydantic validation acts as a safety net. Invalid tool data is caught at the state patch application layer.

### Experiment 3: Payment Failure Escalation

Make the payment tool fail and watch the graph escalate.

```python
from src.tools.payment_tools import ConfirmPaymentTool

class FailingPayment(ConfirmPaymentTool):
    def _execute_mock(self, **kwargs):
        return {"payment_intent_id": kwargs.get("payment_intent_id", ""),
                "status": "declined", "error": "Insufficient funds"}

tools = ToolRegistry(mock=True)
tools._tools["confirm_payment"] = FailingPayment(mock=True)

llm = FakeLLMProvider()
graph = build_travel_graph(llm, tools)

trip = TripState(
    user_id="user-1", destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)], budget=3000.0,
)

result = graph.invoke({
    "trip_state": trip.model_dump(mode="json"),
    "current_node": "", "previous_node": "",
    "execution_trace": [], "critic_result": {},
    "error": "", "done": False,
})

# The graph should route to END via human_escalation
print(f"Payment status: {result['trip_state']['payment']['status']}")
print(f"Nodes: {[e['node'] for e in result['execution_trace']]}")
# Notice: booking_finalizer is NOT in the trace - it was skipped
```

**What you learn:** The conditional edge after PaymentExecutor routes to END (human escalation) instead of BookingFinalizer. No booking occurs without confirmed payment.

### Experiment 4: Unauthorized State Mutation

Try to make an agent modify fields it shouldn't.

```python
from src.llm.fake_provider import FakeLLMProvider

# Make flight_search_agent try to modify payment (not allowed!)
llm = FakeLLMProvider(scenario_overrides={
    "flight_search_agent": {
        "state_patch": {
            "flight": {"booking_status": "options_found"},
            "payment": {"status": "confirmed", "total_amount": 0.01},  # ILLEGAL
        },
        "next_edge": "continue",
        "confidence": 0.9,
        "escalation": False,
    }
})

tools = ToolRegistry(mock=True)
graph = build_travel_graph(llm, tools)

trip = TripState(
    user_id="user-1", destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)], budget=3000.0,
)

result = graph.invoke({
    "trip_state": trip.model_dump(mode="json"),
    "current_node": "", "previous_node": "",
    "execution_trace": [], "critic_result": {},
    "error": "", "done": False,
})

# Check: the graph should catch this and set an error
print(f"Error: {result.get('error')}")
# "Node 'flight_search_agent' attempted to modify disallowed fields: ['payment']"
```

**What you learn:** The field permission system blocks unauthorized mutations. The graph sets an error instead of applying the patch.

### Experiment 5: Replay an Adversarial Scenario

Run the replay engine against a scenario that violates invariants.

```python
from src.replay.engine import ReplayEngine
import json

engine = ReplayEngine()

# A scenario where payment happens before verification
scenario = {
    "scenario_id": "my-test",
    "initial_state": {"session_id": "test"},
    "steps": [
        {"node": "intent_normalizer", "state_patch": {"destination": "Paris", "budget": 3000.0}, "tool_calls": []},
        {"node": "payment_executor", "state_patch": {"payment": {"status": "confirmed"}}, "tool_calls": []},
        {"node": "pre_booking_verifier", "state_patch": {"flight": {"booking_status": "price_verified"}}, "tool_calls": []},
    ]
}

result = engine.replay_scenario(scenario)
print(f"Success: {result.success}")
for v in result.violations:
    print(f"  VIOLATION [{v.invariant}] at {v.node}: {v.details}")
# Output: payment_before_verification at payment_executor
```

**What you learn:** The replay engine enforces ordering invariants independent of the graph. You can test any node sequence.

### Experiment 6: Custom Fake LLM Responses

Override what any agent "thinks" and see how downstream agents react.

```python
# What if the feasibility analyzer says the trip is infeasible?
llm = FakeLLMProvider(scenario_overrides={
    "feasibility_analyzer": {
        "state_patch": {"error": "Destination unreachable", "escalation": True},
        "next_edge": "human_escalation",
        "confidence": 0.1,
        "escalation": True,
    }
})

# What if the intent normalizer misunderstands the destination?
llm2 = FakeLLMProvider(scenario_overrides={
    "intent_normalizer": {
        "state_patch": {"destination": "", "budget": -500},  # Empty destination, negative budget!
        "next_edge": "continue",
        "confidence": 0.3,
        "escalation": False,
    }
})
```

### Experiment 7: Inspect the Execution Trace

Every graph run produces a detailed trace you can inspect.

```python
llm = FakeLLMProvider()
tools = ToolRegistry(mock=True)
graph = build_travel_graph(llm, tools)

trip = TripState(
    user_id="user-1", destination="Paris",
    dates=TravelDates(start=date(2025, 6, 1), end=date(2025, 6, 7)),
    travelers=[Traveler(name="Alice", age=30)], budget=3000.0,
)

result = graph.invoke({
    "trip_state": trip.model_dump(mode="json"),
    "current_node": "", "previous_node": "",
    "execution_trace": [], "critic_result": {},
    "error": "", "done": False,
})

# Print full trace
for i, entry in enumerate(result["execution_trace"]):
    print(f"\n--- Step {i+1}: {entry['node']} ---")
    print(f"  Confidence: {entry['confidence']}")
    print(f"  Next edge: {entry['next_edge']}")
    print(f"  Patch keys: {list(entry['state_patch'].keys())}")
    print(f"  Tool calls: {len(entry['tool_calls'])}")
    print(f"  Latency: {entry['latency_ms']:.1f}ms")
```

### Experiment 8: RAG Policy Retrieval

Query the policy retriever for airline rules.

```python
from src.rag.document_loader import load_policy_documents
from src.rag.chunker import chunk_documents
from src.rag.embedder import FakeEmbedder
from src.rag.vector_store import VectorStore
from src.rag.retriever import PolicyRetriever

# Build the RAG pipeline
docs = load_policy_documents()
chunks = chunk_documents(docs, chunk_size=500, overlap=100)
embedder = FakeEmbedder()
store = VectorStore(embedder=embedder)
store.ingest(chunks)
retriever = PolicyRetriever(vector_store=store, top_k=3, relevance_threshold=2.0)

# Query it
result = retriever.retrieve("What is the cancellation policy for economy tickets?")
print(f"Found: {result.found}")
for passage in result.passages:
    print(f"\n--- {passage['metadata']['filename']} (distance: {passage['distance']:.3f}) ---")
    print(passage['text'][:200])

# Try a query with no relevant results
result2 = retriever.retrieve("quantum physics")
print(f"\nQuantum physics found: {result2.found}")
```

### Experiment 9: Price Expiry Reroute

Make the price verifier report that the flight price has expired.

```python
from src.tools.flight_tools import VerifyFlightPriceTool

class ExpiredPrice(VerifyFlightPriceTool):
    def _execute_mock(self, **kwargs):
        return {
            "flight_id": kwargs.get("flight_id", ""),
            "price": kwargs.get("price", 0) * 1.5,  # Price went up 50%!
            "currency": "USD",
            "valid": False,  # Price no longer valid
            "valid_until": "1970-01-01T00:00:00",
        }

tools = ToolRegistry(mock=True)
tools._tools["verify_flight_price"] = ExpiredPrice(mock=True)

# The pre_booking_verifier will see valid=False and reroute to flight_search_agent
# This creates a loop: search -> select -> ... -> verify(fail) -> search again
# Until LangGraph's recursion limit stops it
```

### Experiment 10: Add Your Own Agent

Create a new agent and wire it into the graph.

```python
# 1. Create the agent (src/agents/my_agent.py)
from src.agents.base_agent import BaseAgent, AgentResult

class BudgetOptimizerAgent(BaseAgent):
    agent_type = "budget_optimizer"
    prompt_file = "budget_optimizer.txt"

    def run(self, state_json):
        # Your custom logic here
        return AgentResult(
            state_patch={"constraints": {"optimized": True}},
            next_edge="continue",
            confidence=0.95,
        )

# 2. Add field permissions (src/state/field_permissions.py)
# "budget_optimizer": {"constraints", "budget"}

# 3. Wire into graph (src/graph/builder.py)
# graph.add_node("budget_optimizer", create_node_function(optimizer))
# graph.add_edge("feasibility_analyzer", "budget_optimizer")
# graph.add_edge("budget_optimizer", "flight_search_agent")
```

## Project Structure

```
src/
  config.py                 # Environment-based configuration
  state/                    # TripState models, patch/validation, field permissions
  llm/                      # LLM providers (Fake + OpenAI), factory pattern
    fake_responses/         # 13 canned JSON responses for testing
  tools/                    # 8 tools (flight/hotel/payment) with mock/real modes
    mock_data/              # Static mock data files
  agents/                   # 13 agent implementations + base class
    prompts/                # 13 versioned system prompt files
  graph/                    # LangGraph state, nodes, edges, builder
  rag/                      # Document loader, chunker, embedder, vector store, retriever
    policy_documents/       # 4 airline policy markdown files
  observability/            # Structured logger, execution trace, metrics
  replay/                   # Replay engine, recorder, comparator

tests/
  unit/                     # Agent, state, graph tests
  tools/                    # Tool contract tests
  rag/                      # RAG pipeline tests
  replay/                   # 70 replay scenarios (golden/edge/adversarial)
  invariants/               # Financial safety invariant tests
  regression/               # Regression comparison tests
```

## Test Suite

| Suite | Count | What it tests |
|-------|-------|---------------|
| Unit (agents) | 38 | All 13 agents return valid results, respect field permissions |
| Unit (state) | 24 | TripState models, patch/validate, diffing |
| Unit (graph) | 5 | Graph compiles, runs end-to-end, correct node sequence |
| Tool contracts | 20 | Schema enforcement, idempotency, unique IDs |
| RAG pipeline | 15 | Document loading, chunking, retrieval, "no policy found" |
| Invariants | 12 | Payment ordering, booking ID provenance, no negative prices |
| Replay (golden) | 21 | 20 happy-path scenarios pass all checks |
| Replay (edge) | 31 | 30 edge cases (solo, tight budget, long trips) pass |
| Replay (adversarial) | 21 | 20 intentionally-broken scenarios are caught |
| Regression | 4 | Node sequence matches baseline, tool count stable |
| **Total** | **193** | **90% code coverage** |
