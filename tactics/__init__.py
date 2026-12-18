"""Team-level tactical controllers, formations, roles, and instructions."""

from tactics.adaptation import (
    AdaptationConfig,
    TacticalAdaptationState,
    apply_mode_to_instruction,
    compute_tactical_urgency,
    step_tactical_adaptation,
)
from tactics.controller import (
    BasicTacticalController,
    create_team_controllers,
    is_tactical_review_due,
)
from tactics.formations import (
    FormationName,
    FormationSlot,
    FormationTemplate,
    create_twenty_two_players,
    get_formation_template,
)
from tactics.instructions import (
    BuildUpStyle,
    TacticalMode,
    TeamInstruction,
    TransitionStyle,
)
from tactics.roles import (
    PlayerRoleInstruction,
    RoleAssignmentKind,
    assign_team_role_instructions,
    enforce_minimum_anchor_spacing,
    estimate_arrival_time_seconds,
    select_presser_by_arrival_time,
)

__all__ = [
    "AdaptationConfig",
    "BasicTacticalController",
    "BuildUpStyle",
    "FormationName",
    "FormationSlot",
    "FormationTemplate",
    "PlayerRoleInstruction",
    "RoleAssignmentKind",
    "TacticalAdaptationState",
    "TacticalMode",
    "TeamInstruction",
    "TransitionStyle",
    "apply_mode_to_instruction",
    "assign_team_role_instructions",
    "compute_tactical_urgency",
    "create_team_controllers",
    "create_twenty_two_players",
    "enforce_minimum_anchor_spacing",
    "estimate_arrival_time_seconds",
    "get_formation_template",
    "is_tactical_review_due",
    "select_presser_by_arrival_time",
    "step_tactical_adaptation",
]
