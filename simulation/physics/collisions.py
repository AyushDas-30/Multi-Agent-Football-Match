"""Swept contact queries and deterministic player-player collision resolution."""

import math

from simulation.coordinates import Position2D, Position3D, Velocity2D, Velocity3D
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState


def _swept_overlap_interval(
    dx: float,
    dy: float,
    dvx: float,
    dvy: float,
    combined_radius_m: float,
    dt: float,
) -> tuple[float, float] | None:
    """Return [t_enter, t_exit] within [0, dt] where circle distance <= radius."""
    r_sq = combined_radius_m * combined_radius_m
    c = dx * dx + dy * dy - r_sq
    a = dvx * dvx + dvy * dvy
    if a == 0.0:
        return (0.0, dt) if c <= 0.0 else None
    b = dx * dvx + dy * dvy
    disc = b * b - a * c
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    t_low = max(0.0, (-b - root) / a)
    t_high = min(dt, (-b + root) / a)
    if t_low > t_high:
        return None
    return (t_low, t_high)


def swept_circle_contact_time(
    pos_a: Position2D,
    vel_a: Velocity2D,
    pos_b: Position2D,
    vel_b: Velocity2D,
    combined_radius_m: float,
    dt: float,
) -> float | None:
    """Return earliest t in [0, dt] when two moving circles touch, else None."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    interval = _swept_overlap_interval(
        pos_a.x - pos_b.x,
        pos_a.y - pos_b.y,
        vel_a.vx - vel_b.vx,
        vel_a.vy - vel_b.vy,
        combined_radius_m,
        dt,
    )
    return interval[0] if interval is not None else None


def _ball_height_at(height: float, vz: float, gravity_mps2: float, t: float) -> float:
    return max(0.0, height + vz * t - 0.5 * gravity_mps2 * t * t)


def swept_ball_player_contact_time(
    ball_pos: Position3D,
    ball_vel: Velocity3D,
    player_pos: Position2D,
    player_vel: Velocity2D,
    reach_radius_m: float,
    reach_height_m: float,
    gravity_mps2: float,
    dt: float,
) -> float | None:
    """Return earliest t in [0, dt] when ball enters reach radius and height."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    interval = _swept_overlap_interval(
        ball_pos.x - player_pos.x,
        ball_pos.y - player_pos.y,
        ball_vel.vx - player_vel.vx,
        ball_vel.vy - player_vel.vy,
        reach_radius_m,
        dt,
    )
    if interval is None:
        return None
    t_low, t_high = interval
    if _ball_height_at(ball_pos.height, ball_vel.vz, gravity_mps2, t_low) <= reach_height_m:
        return t_low
    if _ball_height_at(ball_pos.height, ball_vel.vz, gravity_mps2, t_high) > reach_height_m:
        return None
    # Ball descends across reach_height_m during [t_low, t_high]
    a = 0.5 * gravity_mps2
    b = -ball_vel.vz
    c = reach_height_m - ball_pos.height
    disc = max(0.0, b * b - 4.0 * a * c)
    t_descend = (-b + math.sqrt(disc)) / (2.0 * a)
    if t_low <= t_descend <= t_high:
        return t_descend
    return None


def _separate_pair(
    a: list[float], b: list[float], min_dist: float
) -> None:
    """Mutate [x, y, vx, vy] buffers for a pair of overlapping players."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dist = math.hypot(dx, dy)
    if dist >= min_dist:
        return
    nx, ny = (dx / dist, dy / dist) if dist > 1e-9 else (1.0, 0.0)
    half_overlap = 0.5 * (min_dist - dist)
    a[0] -= half_overlap * nx
    a[1] -= half_overlap * ny
    b[0] += half_overlap * nx
    b[1] += half_overlap * ny

    rel_vn = (b[2] - a[2]) * nx + (b[3] - a[3]) * ny
    if rel_vn < 0.0:
        impulse = 0.5 * rel_vn
        a[2] += impulse * nx
        a[3] += impulse * ny
        b[2] -= impulse * nx
        b[3] -= impulse * ny


def resolve_player_collisions(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    player_radius_m: float,
) -> tuple[PlayerState, ...]:
    """Separate overlapping available players and remove inward normal velocity."""
    min_dist = 2.0 * player_radius_m
    active_sorted = sorted(
        (p for p in players if p.availability == PlayerAvailability.AVAILABLE),
        key=lambda p: p.player_id,
    )
    buffers = {
        p.player_id: [p.x, p.y, p.vx, p.vy] for p in active_sorted
    }
    ids = [p.player_id for p in active_sorted]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            _separate_pair(buffers[ids[i]], buffers[ids[j]], min_dist)

    resolved: list[PlayerState] = []
    for player in players:
        if player.player_id not in buffers:
            resolved.append(player)
            continue
        bx, by, bvx, bvy = buffers[player.player_id]
        clamped = pitch.clamp_position(
            Position2D(x=bx, y=by), margin_m=player_radius_m
        )
        if clamped.x != bx:
            bvx = 0.0
        if clamped.y != by:
            bvy = 0.0
        resolved.append(
            player.model_copy(
                update={"x": clamped.x, "y": clamped.y, "vx": bvx, "vy": bvy}
            )
        )
    return tuple(resolved)
