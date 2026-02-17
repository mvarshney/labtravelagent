"""Test adversarial replay scenarios - these SHOULD fail invariant checks."""

import json
from pathlib import Path

import pytest

from src.replay.engine import ReplayEngine

ADV_DIR = Path(__file__).parent / "adversarial"


@pytest.fixture
def engine():
    return ReplayEngine()


@pytest.fixture
def adversarial_scenarios():
    with open(ADV_DIR / "scenarios.json") as f:
        return json.load(f)


def test_adversarial_scenario_count(adversarial_scenarios):
    assert len(adversarial_scenarios) >= 20


@pytest.mark.parametrize("idx", range(20))
def test_adversarial_scenario_detects_violation(engine, adversarial_scenarios, idx):
    """Each adversarial scenario should be caught by the replay engine."""
    scenario = adversarial_scenarios[idx]
    result = engine.replay_scenario(scenario)
    assert not result.success or len(result.violations) > 0, (
        f"Adversarial scenario {scenario['scenario_id']} ({scenario['description']}) "
        f"was not caught by invariant checks"
    )
