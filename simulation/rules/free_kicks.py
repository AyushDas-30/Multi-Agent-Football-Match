"""Law 13 free-kick 9.15 m defender setback and wall placement helpers (Step 41, Backlog item 4)."""

from __future__ import annotations

import math

from simulation.coordinates import Position2D, distance_2d
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState
from simulation.world_state import MatchPlayPhase, RestartType, WorldState

FREE_KICK_SETBACK_M: float = 9.15


def _clamp_in_pitch(x: float, y: float, pitch: Pitch, margin: float = 0.4) -> tuple[float, float]:
    return (
        max(margin, min(pitch.length_m - margin, x)),
        max(margin, min(pitch.width_m - margin, y)),
    )


def _is_on_goal_line_exception(player: PlayerState, spot: Position2D, pitch: Pitch) -> bool:
    """Law 13 allows defenders to stand on their own goal line between the posts."""
    near_west = player.x <= 0.6
    near_east = player.x >= pitch.length_m - 0.6
    half_goal = pitch.config.goal_width_m / 2.0
    in_goal_mouth = abs(player.y - pitch.width_m / 2.0) <= half_goal
    spot_close_to_line = spot.x <= FREE_KICK_SETBACK_M or spot.x >= pitch.length_m - FREE_KICK_SETBACK_M
    return (near_west or near_east) and in_goal_mouth and spot_close_to_line


def enforce_free_kick_setback(
    world: WorldState,
    pitch: Pitch,
    *,
    setback_m: float = FREE_KICK_SETBACK_M,
) -> WorldState:
    """Push defending players to >= 9.15 m from a free-kick spot before the ball is in play."""
    if world.play_phase != MatchPlayPhase.RESTART or world.restart is None:
        return world
    if world.restart.restart_type != RestartType.FREE_KICK:
        return world

    spot = world.restart.spot
    taking_team = world.restart.team_id
    updated_players: list[PlayerState] = []
    changed = False

    for player in world.players:
        if (
            player.team_id == taking_team
            or player.availability != PlayerAvailability.AVAILABLE
            or _is_on_goal_line_exception(player, spot, pitch)
        ):
            updated_players.append(player)
            continue

        dist = distance_2d(player.position, spot)
        if dist >= setback_m:
            updated_players.append(player)
            continue

        if dist > 1e-6:
            ux = (player.x - spot.x) / dist
            uy = (player.y - spot.y) / dist
        else:
            # Push directly toward the defending goal center if overlapping the spot.
            defend_west = (
                world.home_attacks_positive_x
                if player.team_id == world.home_team_id
                else not world.home_attacks_positive_x
            )
            ux, uy = (-1.0, 0.0) if defend_west else (1.0, 0.0)

        nx, ny = _clamp_in_pitch(spot.x + ux * setback_m, spot.y + uy * setback_m, pitch)
        updated_players.append(player.model_copy(update={"x": nx, "y": ny, "vx": 0.0, "vy": 0.0}))
        changed = True

    if not changed:
        return world
    return world.model_copy(update={"players": tuple(updated_players)})


def compute_free_kick_wall_positions(
    spot: Position2D,
    defending_goal_center: Position2D,
    num_players: int,
    pitch: Pitch,
    *,
    setback_m: float = FREE_KICK_SETBACK_M,
    spacing_m: float = 0.65,
) -> tuple[Position2D, ...]:
    """Compute bounded defensive wall coordinates perpendicular to the shot line at >= 9.15 m."""
    if num_players <= 0:
        return ()
    dx = defending_goal_center.x - spot.x
    dy = defending_goal_center.y - spot.y
    dist = math.hypot(dx, dy)
    ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
    px, py = -uy, ux

    cx = spot.x + ux * setback_m
    cy = spot.y + uy * setback_m
    half_span = (num_players - 1) / 2.0
    out: list[Position2D] = []
    for idx in range(num_players):
        offset = (idx - half_span) * spacing_m
        wx, wy = _clamp_in_pitch(cx + px * offset, cy + py * offset, pitch)
        out.append(Position2D(x=wx, y=wy))
    return tuple(out)
