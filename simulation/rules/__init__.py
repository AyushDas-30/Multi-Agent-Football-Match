"""Match rule modules for goals, pitch boundaries, and match periods."""

from simulation.rules.boundaries import (
    BoundaryCheckResult,
    activate_pending_restart,
    check_pitch_boundaries,
)
from simulation.rules.fouls import CardType, FoulCheckResult, check_fouls_and_cards
from simulation.rules.free_kicks import (
    FREE_KICK_SETBACK_M,
    compute_free_kick_wall_positions,
    enforce_free_kick_setback,
)
from simulation.rules.goals import GoalCheckResult, check_goal_scored
from simulation.rules.offside import (
    OffsideCheckResult,
    check_offside,
    compute_offside_line_x,
    evaluate_pass_offside_candidates,
    is_player_in_offside_position,
)
from simulation.rules.periods import ClockUpdateResult, start_second_half, update_match_clock
from simulation.rules.substitutions import (
    SubstitutionResult,
    apply_substitution,
    can_substitute,
    check_automatic_substitutions,
)

__all__ = [
    "BoundaryCheckResult",
    "CardType",
    "ClockUpdateResult",
    "FREE_KICK_SETBACK_M",
    "FoulCheckResult",
    "GoalCheckResult",
    "OffsideCheckResult",
    "SubstitutionResult",
    "activate_pending_restart",
    "apply_substitution",
    "can_substitute",
    "check_automatic_substitutions",
    "check_fouls_and_cards",
    "check_goal_scored",
    "check_offside",
    "check_pitch_boundaries",
    "compute_free_kick_wall_positions",
    "compute_offside_line_x",
    "enforce_free_kick_setback",
    "evaluate_pass_offside_candidates",
    "is_player_in_offside_position",
    "start_second_half",
    "update_match_clock",
]
