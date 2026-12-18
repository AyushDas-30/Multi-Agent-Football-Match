"""Role-aware action space definitions for player agents (Section 9.4)."""

from simulation.actions.role_space import (
    GOALKEEPER_ACTION_TYPES,
    OUTFIELD_ACTION_TYPES,
    allowed_action_types,
    is_action_allowed_for_role,
)

__all__ = [
    "GOALKEEPER_ACTION_TYPES",
    "OUTFIELD_ACTION_TYPES",
    "allowed_action_types",
    "is_action_allowed_for_role",
]
