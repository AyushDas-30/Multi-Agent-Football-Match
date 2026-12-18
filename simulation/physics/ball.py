"""Ball trajectory, ground friction, aerodynamic drag, gravity, and bounce physics."""

import math

from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import heading_to_unit_vector
from simulation.player_state import PlayerState


def sync_controlled_ball(
    ball: BallState, owner: PlayerState, carry_offset_m: float = 0.0
) -> BallState:
    """Synchronize a CONTROLLED ball with its owning player on the ground."""
    if ball.possession_state != BallPossessionState.CONTROLLED:
        raise ValueError("sync_controlled_ball requires CONTROLLED ball state.")
    if ball.owner_id != owner.player_id:
        raise ValueError("Ball owner_id does not match provided owner.")
    ux, uy = heading_to_unit_vector(owner.facing_angle)
    return ball.model_copy(
        update={
            "x": owner.x + carry_offset_m * ux,
            "y": owner.y + carry_offset_m * uy,
            "height": 0.0,
            "vx": owner.vx,
            "vy": owner.vy,
            "vz": 0.0,
        }
    )


def _step_ground_roll(
    x: float, y: float, vx: float, vy: float, friction_mps2: float, dt: float
) -> tuple[float, float, float, float]:
    speed = math.hypot(vx, vy)
    if speed == 0.0 or dt <= 0.0:
        return (x, y, vx, vy)
    new_speed = max(0.0, speed - friction_mps2 * dt)
    scale = new_speed / speed
    new_vx = vx * scale
    new_vy = vy * scale
    return (x + new_vx * dt, y + new_vy * dt, new_vx, new_vy)


def _ground_impact_time(height: float, vz: float, gravity_mps2: float, dt: float) -> float:
    discriminant = vz * vz + 2.0 * gravity_mps2 * height
    t_hit = (vz + math.sqrt(max(0.0, discriminant))) / gravity_mps2
    return min(max(t_hit, 0.0), dt)


def _step_airborne_ball(
    ball: BallState, physics: PhysicsConfig, dt: float
) -> tuple[float, float, float, float, float, float]:
    drag_factor = max(0.0, 1.0 - physics.ball_air_drag_per_s * dt)
    vx = ball.vx * drag_factor
    vy = ball.vy * drag_factor
    g = physics.gravity_mps2
    next_height = ball.height + ball.vz * dt - 0.5 * g * dt * dt
    if next_height > 0.0:
        return (
            ball.x + vx * dt,
            ball.y + vy * dt,
            next_height,
            vx,
            vy,
            ball.vz - g * dt,
        )

    t_hit = _ground_impact_time(ball.height, ball.vz, g, dt)
    hit_x = ball.x + vx * t_hit
    hit_y = ball.y + vy * t_hit
    vz_impact = ball.vz - g * t_hit
    vz_bounce = -physics.bounce_coefficient * vz_impact
    dt_rem = max(0.0, dt - t_hit)
    if vz_bounce <= physics.min_bounce_speed_mps:
        rx, ry, rvx, rvy = _step_ground_roll(
            hit_x, hit_y, vx, vy, physics.ball_ground_friction_mps2, dt_rem
        )
        return (rx, ry, 0.0, rvx, rvy, 0.0)

    bounced_height = vz_bounce * dt_rem - 0.5 * g * dt_rem * dt_rem
    if bounced_height <= 0.0:
        return (hit_x + vx * dt_rem, hit_y + vy * dt_rem, 0.0, vx, vy, 0.0)
    return (
        hit_x + vx * dt_rem,
        hit_y + vy * dt_rem,
        bounced_height,
        vx,
        vy,
        vz_bounce - g * dt_rem,
    )


def step_ball_physics(ball: BallState, physics: PhysicsConfig, dt: float) -> BallState:
    """Integrate free or airborne ball physics for one fixed step dt."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if ball.possession_state == BallPossessionState.DEAD:
        if ball.vx == 0.0 and ball.vy == 0.0 and ball.vz == 0.0:
            return ball
        return ball.model_copy(update={"vx": 0.0, "vy": 0.0, "vz": 0.0})
    if ball.possession_state == BallPossessionState.CONTROLLED:
        return ball

    if ball.height > 0.0 or ball.vz > 0.0:
        nx, ny, nh, nvx, nvy, nvz = _step_airborne_ball(ball, physics, dt)
    else:
        nx, ny, nvx, nvy = _step_ground_roll(
            ball.x, ball.y, ball.vx, ball.vy, physics.ball_ground_friction_mps2, dt
        )
        nh, nvz = 0.0, 0.0
    return ball.model_copy(
        update={"x": nx, "y": ny, "height": nh, "vx": nvx, "vy": nvy, "vz": nvz}
    )
