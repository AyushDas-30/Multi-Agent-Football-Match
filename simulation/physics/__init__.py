"""Physics simulation subpackage for movement, ball motion, and collisions."""

from simulation.physics.ball import step_ball_physics, sync_controlled_ball
from simulation.physics.collisions import (
    resolve_player_collisions,
    swept_ball_player_contact_time,
    swept_circle_contact_time,
)
from simulation.physics.goalkeeper import (
    GoalkeeperSaveResult,
    attempt_goalkeeper_save,
    compute_distribution_velocity,
    step_goalkeeper_dive_recovery,
)
from simulation.physics.movement import (
    MovementCommand,
    effective_max_speed,
    step_player_heading,
    step_player_movement,
    step_player_stamina,
    step_player_velocity,
)
from simulation.physics.possession import (
    BallContactRecord,
    ContactOutcome,
    PossessionResolutionResult,
    resolve_possession,
)

__all__ = [
    "BallContactRecord",
    "ContactOutcome",
    "GoalkeeperSaveResult",
    "MovementCommand",
    "PossessionResolutionResult",
    "attempt_goalkeeper_save",
    "compute_distribution_velocity",
    "effective_max_speed",
    "resolve_player_collisions",
    "resolve_possession",
    "step_ball_physics",
    "step_goalkeeper_dive_recovery",
    "step_player_heading",
    "step_player_movement",
    "step_player_stamina",
    "step_player_velocity",
    "swept_ball_player_contact_time",
    "swept_circle_contact_time",
    "sync_controlled_ball",
]
