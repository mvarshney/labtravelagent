"""Test golden path replay scenarios."""

import json
from pathlib import Path

import pytest

from src.replay.engine import ReplayEngine

GOLDEN_DIR = Path(__file__).parent / "golden"


@pytest.fixture
def engine():
    return ReplayEngine()


@pytest.fixture
def golden_scenarios():
    with open(GOLDEN_DIR / "scenarios.json") as f:
        return json.load(f)


def test_golden_scenario_count(golden_scenarios):
    assert len(golden_scenarios) >= 20


@pytest.mark.parametrize("idx", range(20))
def test_golden_scenario(engine, golden_scenarios, idx):
    scenario = golden_scenarios[idx]
    result = engine.replay_scenario(scenario)
    violations = [f"{v.invariant}: {v.details}" for v in result.violations]
    assert result.success, (
        f"Golden scenario {scenario['scenario_id']} failed: {violations}"
    )
