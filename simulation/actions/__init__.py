"""Action schemas, validation, role permissions, and execution models."""

from importlib import import_module

from simulation.actions.schemas import (
    Action,
    ActionLifecycleState,
    ActionPhase,
    ActionType,
    ClearAction,
    DribbleAction,
    GoalkeeperAction,
    GoalkeeperActionKind,
    HoldAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PassType,
    PressAction,
    ShootAction,
    ShotType,
    TackleAction,
)

# Defer higher-level role_space/validation/execution imports so modules importing
# simulation.actions.schemas (config, ball_state, player_state) avoid circular loads.
_LAZY_SUBMODULES: dict[str, str] = {
    "ActionResolutionResult": "simulation.actions.execution",
    "action_to_movement_command": "simulation.actions.execution",
    "clear_pending_actions": "simulation.actions.execution",
    "compute_clear_velocity": "simulation.actions.execution",
    "compute_pass_velocity": "simulation.actions.execution",
    "compute_shot_velocity": "simulation.actions.execution",
    "resolve_actions": "simulation.actions.execution",
    "GOALKEEPER_ACTION_TYPES": "simulation.actions.role_space",
    "OUTFIELD_ACTION_TYPES": "simulation.actions.role_space",
    "allowed_action_types": "simulation.actions.role_space",
    "is_action_allowed_for_role": "simulation.actions.role_space",
    "ValidationResult": "simulation.actions.validation",
    "validate_actions": "simulation.actions.validation",
    "validate_player_action": "simulation.actions.validation",
}


def __getattr__(name: str):
    module_name = _LAZY_SUBMODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name), name)

__all__ = [
    "Action",
    "ActionLifecycleState",
    "ActionPhase",
    "ActionResolutionResult",
    "ActionType",
    "ClearAction",
    "DribbleAction",
    "GOALKEEPER_ACTION_TYPES",
    "GoalkeeperAction",
    "GoalkeeperActionKind",
    "HoldAction",
    "InterceptAction",
    "MoveAction",
    "OUTFIELD_ACTION_TYPES",
    "PassAction",
    "PassType",
    "PressAction",
    "ShootAction",
    "ShotType",
    "TackleAction",
    "ValidationResult",
    "action_to_movement_command",
    "allowed_action_types",
    "clear_pending_actions",
    "compute_clear_velocity",
    "compute_pass_velocity",
    "compute_shot_velocity",
    "is_action_allowed_for_role",
    "resolve_actions",
    "validate_actions",
    "validate_player_action",
]
