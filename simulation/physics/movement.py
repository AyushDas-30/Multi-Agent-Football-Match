"""Player locomotion physics: heading turn rate, acceleration, braking, and stamina."""

import math

from pydantic import BaseModel, ConfigDict, Field

from simulation.config import PhysicsConfig
from simulation.coordinates import (
    CanonicalAngle,
    FiniteFloat,
    angle_difference,
    heading_to_unit_vector,
    normalize_angle,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState


class MovementCommand(BaseModel):
    """Desired movement direction and normalized effort intensity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    direction: CanonicalAngle
    intensity: FiniteFloat = Field(ge=0.0, le=1.0)


def effective_max_speed(player: PlayerState, physics: PhysicsConfig) -> float:
    """Scale player maximum speed smoothly with remaining stamina."""
    stamina_ratio = player.stamina / 100.0
    factor = physics.min_stamina_speed_factor + (
        (1.0 - physics.min_stamina_speed_factor) * stamina_ratio
    )
    return player.movement_constraints.max_speed_mps * factor


def step_player_heading(
    current_angle: float,
    target_direction: float | None,
    max_turn_rate_radps: float,
    dt: float,
) -> float:
    """Rotate facing angle toward target_direction subject to turn_rate * dt."""
    if target_direction is None:
        return current_angle
    delta = angle_difference(current_angle, target_direction)
    max_step = max_turn_rate_radps * dt
    clamped = max(-max_step, min(delta, max_step))
    return normalize_angle(current_angle + clamped)


def _is_braking_step(
    vx: float,
    vy: float,
    target_vx: float,
    target_vy: float,
    command: MovementCommand | None,
) -> bool:
    if command is None or command.intensity == 0.0:
        return True
    dvx = target_vx - vx
    dvy = target_vy - vy
    if (vx * dvx + vy * dvy) >= 0.0:
        return False
    target_speed = math.hypot(target_vx, target_vy)
    current_speed = math.hypot(vx, vy)
    return target_speed <= current_speed or (vx * target_vx + vy * target_vy) < 0.0


def _cap_velocity(vx: float, vy: float, max_speed: float) -> tuple[float, float]:
    speed = math.hypot(vx, vy)
    if speed <= max_speed or speed == 0.0:
        return (vx, vy)
    scale = max_speed / speed
    return (vx * scale, vy * scale)


def step_player_velocity(
    player: PlayerState,
    command: MovementCommand | None,
    physics: PhysicsConfig,
    dt: float,
) -> tuple[float, float]:
    """Update velocity under acceleration/braking limits and cap to max speed."""
    max_speed = effective_max_speed(player, physics)
    if command is None or command.intensity == 0.0:
        target_vx, target_vy = 0.0, 0.0
    else:
        ux, uy = heading_to_unit_vector(command.direction)
        target_speed = command.intensity * max_speed
        target_vx, target_vy = target_speed * ux, target_speed * uy

    dvx = target_vx - player.vx
    dvy = target_vy - player.vy
    dv_norm = math.hypot(dvx, dvy)
    if dv_norm == 0.0:
        return _cap_velocity(player.vx, player.vy, max_speed)

    constraints = player.movement_constraints
    braking = _is_braking_step(player.vx, player.vy, target_vx, target_vy, command)
    rate = constraints.max_deceleration_mps2 if braking else constraints.max_acceleration_mps2
    max_delta = rate * dt
    if dv_norm > max_delta:
        scale = max_delta / dv_norm
        dvx *= scale
        dvy *= scale
    return _cap_velocity(player.vx + dvx, player.vy + dvy, max_speed)


def step_player_movement(
    player: PlayerState,
    command: MovementCommand | None,
    pitch: Pitch,
    physics: PhysicsConfig,
    dt: float,
) -> PlayerState:
    """Advance one player's heading, velocity, and clamped pitch position by dt."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if player.availability != PlayerAvailability.AVAILABLE:
        return player.model_copy(update={"vx": 0.0, "vy": 0.0})

    target_dir = command.direction if command is not None else None
    new_heading = step_player_heading(
        player.facing_angle,
        target_dir,
        player.movement_constraints.max_turn_rate_radps,
        dt,
    )
    new_vx, new_vy = step_player_velocity(player, command, physics, dt)
    raw_x = player.x + new_vx * dt
    raw_y = player.y + new_vy * dt
    clamped = pitch.clamp_position(
        player.position.model_copy(update={"x": raw_x, "y": raw_y}),
        margin_m=physics.player_radius_m,
    )
    if clamped.x != raw_x:
        new_vx = 0.0
    if clamped.y != raw_y:
        new_vy = 0.0
    return player.model_copy(
        update={
            "x": clamped.x,
            "y": clamped.y,
            "vx": new_vx,
            "vy": new_vy,
            "facing_angle": new_heading,
        }
    )


def step_player_stamina(
    player: PlayerState, physics: PhysicsConfig, dt: float
) -> PlayerState:
    """Update stamina based on current movement effort relative to max speed."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if player.availability != PlayerAvailability.AVAILABLE:
        return player
    effort = min(1.0, player.speed_mps / player.movement_constraints.max_speed_mps)
    if effort > 0.3:
        delta = -physics.stamina_drain_per_second * ((effort - 0.3) / 0.7) * dt
    else:
        delta = physics.stamina_recovery_per_second * ((0.3 - effort) / 0.3) * dt
    new_stamina = min(100.0, max(0.0, player.stamina + delta))
    if new_stamina == player.stamina:
        return player
    return player.model_copy(update={"stamina": new_stamina})
