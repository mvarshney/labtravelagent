"""Test edge case replay scenarios."""

import json
from pathlib import Path

import pytest

from src.replay.engine import ReplayEngine

EDGE_DIR = Path(__file__).parent / "edge_cases"


@pytest.fixture
def engine():
    return ReplayEngine()


@pytest.fixture
def edge_scenarios():
    with open(EDGE_DIR / "scenarios.json") as f:
        return json.load(f)


def test_edge_scenario_count(edge_scenarios):
    assert len(edge_scenarios) >= 30


@pytest.mark.parametrize("idx", range(30))
def test_edge_scenario(engine, edge_scenarios, idx):
    scenario = edge_scenarios[idx]
    result = engine.replay_scenario(scenario)
    violations = [f"{v.invariant}: {v.details}" for v in result.violations]
    assert result.success, (
        f"Edge scenario {scenario['scenario_id']} failed: {violations}"
    )
