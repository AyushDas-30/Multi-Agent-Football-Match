"""Role-aware action permission definitions inside simulation.actions."""

from simulation.actions.schemas import ActionType
from simulation.player_state import PlayerRole

OUTFIELD_ACTION_TYPES: frozenset[ActionType] = frozenset(
    {
        ActionType.MOVE,
        ActionType.PASS,
        ActionType.SHOOT,
        ActionType.DRIBBLE,
        ActionType.TACKLE,
        ActionType.INTERCEPT,
        ActionType.PRESS,
        ActionType.HOLD,
        ActionType.CLEAR,
    }
)

GOALKEEPER_ACTION_TYPES: frozenset[ActionType] = frozenset(
    {
        ActionType.MOVE,
        ActionType.PASS,
        ActionType.DRIBBLE,
        ActionType.INTERCEPT,
        ActionType.HOLD,
        ActionType.CLEAR,
        ActionType.GOALKEEPER,
    }
)


def allowed_action_types(role: PlayerRole) -> frozenset[ActionType]:
    """Return the set of ActionType values permitted for a given player role."""
    if role == PlayerRole.GK:
        return GOALKEEPER_ACTION_TYPES
    return OUTFIELD_ACTION_TYPES


def is_action_allowed_for_role(role: PlayerRole, action_type: ActionType) -> bool:
    """Return True when the role is permitted to propose the action_type."""
    return action_type in allowed_action_types(role)
