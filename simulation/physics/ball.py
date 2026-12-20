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


def _air_drag_factor(ball: BallState, physics: PhysicsConfig, dt: float) -> float:
    speed = (
        math.sqrt(ball.vx * ball.vx + ball.vy * ball.vy + ball.vz * ball.vz)
        if physics.ball_air_drag_vertical_enabled
        else math.hypot(ball.vx, ball.vy)
    )
    drag_rate = physics.ball_air_drag_per_s + physics.ball_air_drag_quadratic_per_m * speed
    return max(0.0, 1.0 - drag_rate * dt)


def _step_airborne_ball(
    ball: BallState, physics: PhysicsConfig, dt: float
) -> tuple[float, float, float, float, float, float]:
    drag_factor = _air_drag_factor(ball, physics, dt)
    vx = ball.vx * drag_factor
    vy = ball.vy * drag_factor
    vz = ball.vz * drag_factor if physics.ball_air_drag_vertical_enabled else ball.vz
    g = physics.gravity_mps2
    next_height = ball.height + vz * dt - 0.5 * g * dt * dt
    if next_height > 0.0:
        return (
            ball.x + vx * dt,
            ball.y + vy * dt,
            next_height,
            vx,
            vy,
            vz - g * dt,
        )

    t_hit = _ground_impact_time(ball.height, vz, g, dt)
    hit_x = ball.x + vx * t_hit
    hit_y = ball.y + vy * t_hit
    vz_impact = vz - g * t_hit
    vz_bounce = -physics.bounce_coefficient * vz_impact
    vx_bounce = vx * physics.ball_bounce_horizontal_damping
    vy_bounce = vy * physics.ball_bounce_horizontal_damping
    dt_rem = max(0.0, dt - t_hit)
    if vz_bounce <= physics.min_bounce_speed_mps:
        rx, ry, rvx, rvy = _step_ground_roll(
            hit_x, hit_y, vx_bounce, vy_bounce, physics.ball_ground_friction_mps2, dt_rem
        )
        return (rx, ry, 0.0, rvx, rvy, 0.0)

    bounced_height = vz_bounce * dt_rem - 0.5 * g * dt_rem * dt_rem
    if bounced_height <= 0.0:
        if physics.use_calibrated_bounce_friction:
            rx, ry, rvx, rvy = _step_ground_roll(
                hit_x, hit_y, vx_bounce, vy_bounce, physics.ball_ground_friction_mps2, dt_rem
            )
            return (rx, ry, 0.0, rvx, rvy, 0.0)
        return (hit_x + vx * dt_rem, hit_y + vy * dt_rem, 0.0, vx, vy, 0.0)
    return (
        hit_x + vx_bounce * dt_rem,
        hit_y + vy_bounce * dt_rem,
        bounced_height,
        vx_bounce,
        vy_bounce,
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
    update: dict[str, object] = {
        "x": nx,
        "y": ny,
        "height": nh,
        "vx": nvx,
        "vy": nvy,
        "vz": nvz,
    }
    if (
        physics.settle_in_flight_ball_to_free
        and ball.possession_state == BallPossessionState.IN_FLIGHT
        and nh == 0.0
        and nvz == 0.0
        and math.hypot(nvx, nvy) <= 1e-4
    ):
        update["possession_state"] = BallPossessionState.FREE
    return ball.model_copy(update=update)


def step_ball_physics_substepped(
    ball: BallState, physics: PhysicsConfig, dt: float, *, substeps: int = 1
) -> BallState:
    """Integrate free ball motion using fixed substeps for high-speed accuracy (Step 38)."""
    if substeps < 1:
        raise ValueError("substeps must be >= 1.")
    if substeps == 1:
        return step_ball_physics(ball, physics, dt)
    sub_dt = dt / float(substeps)
    current = ball
    for _ in range(substeps):
        current = step_ball_physics(current, physics, sub_dt)
    return current


def measure_kick_trajectory(
    speed_mps: float,
    vz_mps: float,
    physics: PhysicsConfig,
    *,
    dt: float = 0.05,
    max_time_s: float = 12.0,
) -> dict[str, float | int]:
    """Measure stopping distance, travel time, max height, and bounces for a known kick."""
    ball = BallState(
        x=0.0,
        y=34.0,
        height=0.0,
        vx=speed_mps,
        vy=0.0,
        vz=vz_mps,
        possession_state=BallPossessionState.IN_FLIGHT if vz_mps > 0.0 else BallPossessionState.FREE,
    )
    max_h = 0.0
    bounces = 0
    was_airborne = vz_mps > 0.0
    elapsed = 0.0
    steps = max(1, int(round(max_time_s / dt)))
    for _ in range(steps):
        prev_vz = ball.vz
        ball = step_ball_physics(ball, physics, dt)
        elapsed += dt
        max_h = max(max_h, ball.height)
        if was_airborne and prev_vz < 0.0 and ball.vz > 0.0:
            bounces += 1
        was_airborne = ball.height > 0.0 or ball.vz > 0.0
        if not was_airborne and ball.ground_speed_mps <= 1e-4:
            break
    return {
        "stopping_distance_m": round(ball.x, 3),
        "travel_time_s": round(elapsed, 3),
        "max_height_m": round(max_h, 3),
        "bounce_count": bounces,
    }
