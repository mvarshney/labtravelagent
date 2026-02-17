"""State patch utilities: apply, validate, and diff TripState objects."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from deepdiff import DeepDiff

from src.state.field_permissions import FIELD_PERMISSIONS
from src.state.trip_state import TripState


def apply_patch(old_state: TripState, patch: dict[str, Any]) -> TripState:
    """Apply a state_patch dict to produce a new TripState.

    Performs a shallow merge at the top level, deep merge for nested dicts/models.
    """
    data = old_state.model_dump()
    for key, value in patch.items():
        if key in data and isinstance(data[key], dict) and isinstance(value, dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return TripState.model_validate(data)


def validate_patch(
    old_state: TripState, patch: dict[str, Any], node_name: str
) -> tuple[bool, str]:
    """Check whether a patch only touches fields allowed for the given node.

    Returns (is_valid, error_message).
    """
    allowed = FIELD_PERMISSIONS.get(node_name)
    if allowed is None:
        return False, f"Unknown node: {node_name}"

    disallowed = set(patch.keys()) - allowed - {"audit_log", "current_node"}
    if disallowed:
        return False, (
            f"Node '{node_name}' attempted to modify disallowed fields: "
            f"{sorted(disallowed)}"
        )
    return True, ""


def diff_states(old_state: TripState, new_state: TripState) -> dict[str, Any]:
    """Compute a human-readable diff between two TripState objects."""
    old = old_state.model_dump(mode="json")
    new = new_state.model_dump(mode="json")
    diff = DeepDiff(old, new, ignore_order=True)
    return dict(diff) if diff else {}
