"""Goalkeeper save, catch, parry, dive recovery, and distribution physics."""

import math

from pydantic import BaseModel, ConfigDict

from simulation.actions.schemas import GoalkeeperAction, GoalkeeperActionKind
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, heading_to_unit_vector, normalize_angle
from simulation.physics.ball import step_ball_physics, sync_controlled_ball
from simulation.physics.collisions import swept_ball_player_contact_time
from simulation.player_state import GoalkeeperState, PlayerAvailability, PlayerRole, PlayerState


class GoalkeeperSaveResult(BaseModel):
    """Outcome of a goalkeeper catch or parry attempt during one tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    saved: bool = False
    caught: bool = False
    ball: BallState
    goalkeeper: PlayerState


def step_goalkeeper_dive_recovery(player: PlayerState) -> PlayerState:
    """Decrement dive recovery counter on a goalkeeper once per tick."""
    gk_state = player.goalkeeper_state
    if gk_state is None or not gk_state.is_diving:
        return player
    remaining = gk_state.dive_ticks_remaining - 1
    if remaining <= 0:
        next_gk = gk_state.model_copy(
            update={"is_diving": False, "dive_direction": None, "dive_ticks_remaining": 0}
        )
    else:
        next_gk = gk_state.model_copy(update={"dive_ticks_remaining": remaining})
    return player.model_copy(update={"goalkeeper_state": next_gk})


def compute_distribution_velocity(
    ball_pos: Position2D,
    action: GoalkeeperAction,
    physics: PhysicsConfig,
    fallback_angle: float = 0.0,
) -> tuple[float, float, float]:
    """Compute (vx, vy, vz) in m/s for goalkeeper distribution."""
    if action.target_position is not None:
        dx = action.target_position.x - ball_pos.x
        dy = action.target_position.y - ball_pos.y
        dist = math.hypot(dx, dy)
        ux, uy = (dx / dist, dy / dist) if dist > 1e-9 else heading_to_unit_vector(fallback_angle)
    else:
        angle = action.direction if action.direction is not None else fallback_angle
        ux, uy = heading_to_unit_vector(angle)

    power = action.power if action.power is not None else 0.6
    speed = physics.min_pass_speed_mps + power * (
        physics.max_pass_speed_mps - physics.min_pass_speed_mps
    )
    vz = 0.0
    if power >= 0.65:
        loft_ratio = (power - 0.65) / 0.35
        vz = physics.min_lofted_vz_mps * (0.5 + 0.5 * loft_ratio)
    return (speed * ux, speed * uy, vz)


def _default_parry_angle(
    ball_hit: BallState, goalkeeper: PlayerState, pitch_length_m: float, pitch_width_m: float
) -> float:
    push_x = 1.0 if goalkeeper.x < (pitch_length_m / 2.0) else -1.0
    push_y = 1.0 if ball_hit.y >= (pitch_width_m / 2.0) else -1.0
    return math.atan2(push_y * 1.2, push_x * 0.6)


def _apply_catch(
    ball_hit: BallState, goalkeeper: PlayerState, physics: PhysicsConfig
) -> GoalkeeperSaveResult:
    caught = ball_hit.model_copy(
        update={
            "possession_state": BallPossessionState.CONTROLLED,
            "owner_id": goalkeeper.player_id,
            "last_touch_player_id": goalkeeper.player_id,
            "last_touch_team_id": goalkeeper.team_id,
            "action_origin": None,
        }
    )
    synced = sync_controlled_ball(caught, goalkeeper, physics.ball_carry_offset_m)
    return GoalkeeperSaveResult(
        saved=True, caught=True, ball=synced, goalkeeper=goalkeeper
    )


def _apply_parry(
    ball_hit: BallState,
    goalkeeper: PlayerState,
    parry_angle: float,
    ball_speed: float,
    physics: PhysicsConfig,
) -> GoalkeeperSaveResult:
    ux, uy = heading_to_unit_vector(parry_angle)
    parry_speed = max(4.0, ball_speed * physics.goalkeeper_parry_speed_factor)
    parried = ball_hit.model_copy(
        update={
            "vx": parry_speed * ux,
            "vy": parry_speed * uy,
            "vz": max(0.0, ball_hit.vz * 0.3),
            "possession_state": BallPossessionState.FREE,
            "owner_id": None,
            "last_touch_player_id": goalkeeper.player_id,
            "last_touch_team_id": goalkeeper.team_id,
            "action_origin": None,
        }
    )
    gk_state = goalkeeper.goalkeeper_state or GoalkeeperState()
    updated_gk = goalkeeper.model_copy(
        update={
            "goalkeeper_state": gk_state.model_copy(
                update={
                    "is_diving": True,
                    "dive_direction": normalize_angle(parry_angle),
                    "dive_ticks_remaining": physics.goalkeeper_dive_recovery_ticks,
                }
            )
        }
    )
    return GoalkeeperSaveResult(
        saved=True, caught=False, ball=parried, goalkeeper=updated_gk
    )


def attempt_goalkeeper_save(
    ball: BallState,
    goalkeeper: PlayerState,
    action: GoalkeeperAction,
    pitch_length_m: float,
    pitch_width_m: float,
    physics: PhysicsConfig,
    dt: float,
) -> GoalkeeperSaveResult:
    """Resolve a goalkeeper catch or parry against a live incoming ball."""
    if action.kind not in {GoalkeeperActionKind.CATCH, GoalkeeperActionKind.PARRY}:
        return GoalkeeperSaveResult(saved=False, ball=ball, goalkeeper=goalkeeper)
    gk_state = goalkeeper.goalkeeper_state
    if (
        goalkeeper.role != PlayerRole.GK
        or goalkeeper.availability != PlayerAvailability.AVAILABLE
        or gk_state is None
        or not gk_state.can_handle_ball
        or gk_state.is_diving
        or ball.possession_state
        not in {
            BallPossessionState.IN_FLIGHT,
            BallPossessionState.FREE,
            BallPossessionState.CONTESTED,
        }
    ):
        return GoalkeeperSaveResult(saved=False, ball=ball, goalkeeper=goalkeeper)

    t_hit = swept_ball_player_contact_time(
        ball.position_3d,
        ball.velocity,
        goalkeeper.position,
        goalkeeper.velocity,
        physics.goalkeeper_reach_radius_m,
        physics.goalkeeper_reach_height_m,
        physics.gravity_mps2,
        dt,
    )
    if t_hit is None:
        return GoalkeeperSaveResult(saved=False, ball=ball, goalkeeper=goalkeeper)

    ball_hit = step_ball_physics(ball, physics, t_hit) if t_hit > 0.0 else ball
    ball_speed = math.sqrt(ball_hit.vx**2 + ball_hit.vy**2 + ball_hit.vz**2)
    if (
        action.kind == GoalkeeperActionKind.CATCH
        and ball_speed <= physics.goalkeeper_catch_speed_limit_mps
    ):
        return _apply_catch(ball_hit, goalkeeper, physics)

    parry_angle = (
        action.direction
        if action.direction is not None
        else _default_parry_angle(ball_hit, goalkeeper, pitch_length_m, pitch_width_m)
    )
    return _apply_parry(ball_hit, goalkeeper, parry_angle, ball_speed, physics)
