"""Pitch boundary exit detection and throw-in / goal-kick / corner-kick restarts."""

from enum import Enum

from pydantic import BaseModel, ConfigDict

from simulation.actions.execution import clear_pending_actions
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole
from simulation.world_state import (
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


class _ExitEdge(str, Enum):
    SOUTH_TOUCH = "south_touch"
    NORTH_TOUCH = "north_touch"
    WEST_GOAL_LINE = "west_goal_line"
    EAST_GOAL_LINE = "east_goal_line"


class BoundaryCheckResult(BaseModel):
    """Result of checking whether the live ball exited pitch boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    exited: bool = False
    events: tuple[MatchEvent, ...] = ()


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _earliest_boundary_exit(
    prev_ball: BallState, curr_ball: BallState, pitch: Pitch, r: float
) -> tuple[_ExitEdge, Position2D] | None:
    candidates: list[tuple[float, _ExitEdge, Position2D]] = []
    dx = curr_ball.x - prev_ball.x
    dy = curr_ball.y - prev_ball.y

    if dy != 0.0 and prev_ball.y > -r and curr_ball.y <= -r:
        t = (-r - prev_ball.y) / dy
        cx = _clamp(prev_ball.x + t * dx, 0.0, pitch.length_m)
        candidates.append((t, _ExitEdge.SOUTH_TOUCH, Position2D(x=cx, y=0.0)))
    if dy != 0.0 and prev_ball.y < pitch.width_m + r and curr_ball.y >= pitch.width_m + r:
        t = (pitch.width_m + r - prev_ball.y) / dy
        cx = _clamp(prev_ball.x + t * dx, 0.0, pitch.length_m)
        candidates.append((t, _ExitEdge.NORTH_TOUCH, Position2D(x=cx, y=pitch.width_m)))
    if dx != 0.0 and prev_ball.x > -r and curr_ball.x <= -r:
        t = (-r - prev_ball.x) / dx
        cy = _clamp(prev_ball.y + t * dy, 0.0, pitch.width_m)
        candidates.append((t, _ExitEdge.WEST_GOAL_LINE, Position2D(x=0.0, y=cy)))
    if dx != 0.0 and prev_ball.x < pitch.length_m + r and curr_ball.x >= pitch.length_m + r:
        t = (pitch.length_m + r - prev_ball.x) / dx
        cy = _clamp(prev_ball.y + t * dy, 0.0, pitch.width_m)
        candidates.append((t, _ExitEdge.EAST_GOAL_LINE, Position2D(x=pitch.length_m, y=cy)))

    if not candidates:
        return None
    _, edge, crossing = min(candidates, key=lambda item: (item[0], item[1].value))
    return (edge, crossing)


def _select_restart_taker(
    world: WorldState, team_id: str, restart_type: RestartType, spot: Position2D
) -> str | None:
    available = [
        p
        for p in world.players_for_team(team_id)
        if p.availability == PlayerAvailability.AVAILABLE
    ]
    if not available:
        return None
    if restart_type == RestartType.GOAL_KICK:
        gks = [p for p in available if p.role == PlayerRole.GK]
        if gks:
            return gks[0].player_id
    return min(available, key=lambda p: (distance_2d(p.position, spot), p.player_id)).player_id


def _classify_restart(
    edge: _ExitEdge,
    crossing: Position2D,
    world: WorldState,
    pitch: Pitch,
) -> tuple[RestartType, MatchEventType, str, Position2D]:
    last_team = world.ball.last_touch_team_id
    if edge in {_ExitEdge.SOUTH_TOUCH, _ExitEdge.NORTH_TOUCH}:
        if last_team == world.home_team_id:
            team_id = world.away_team_id
        elif last_team == world.away_team_id:
            team_id = world.home_team_id
        else:
            team_id = world.away_team_id
        return (RestartType.THROW_IN, MatchEventType.THROW_IN, team_id, crossing)

    west_end = edge == _ExitEdge.WEST_GOAL_LINE
    if west_end:
        defending = world.home_team_id if world.home_attacks_positive_x else world.away_team_id
    else:
        defending = world.away_team_id if world.home_attacks_positive_x else world.home_team_id
    attacking = world.away_team_id if defending == world.home_team_id else world.home_team_id

    if last_team == defending:
        corner_y = 0.0 if crossing.y < pitch.width_m / 2.0 else pitch.width_m
        corner_spot = Position2D(x=crossing.x, y=corner_y)
        return (RestartType.CORNER_KICK, MatchEventType.CORNER_KICK, attacking, corner_spot)

    goal_area = pitch.west_goal_area if west_end else pitch.east_goal_area
    spot_x = goal_area.x_max if west_end else goal_area.x_min
    goal_kick_spot = Position2D(x=spot_x, y=pitch.center.y)
    return (RestartType.GOAL_KICK, MatchEventType.GOAL_KICK, defending, goal_kick_spot)


def check_pitch_boundaries(
    prev_ball: BallState,
    world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
) -> BoundaryCheckResult:
    """Detect whole-ball boundary exits and configure throw-in, goal kick, or corner."""
    if world.play_phase != MatchPlayPhase.LIVE:
        return BoundaryCheckResult(world=world)
    exit_info = _earliest_boundary_exit(prev_ball, world.ball, pitch, physics.ball_radius_m)
    if exit_info is None:
        return BoundaryCheckResult(world=world)

    edge, crossing = exit_info
    restart_type, event_type, team_id, spot = _classify_restart(edge, crossing, world, pitch)
    taker_id = _select_restart_taker(world, team_id, restart_type, spot)
    cleared_players = clear_pending_actions(world.players)
    dead_ball = BallState(
        x=spot.x,
        y=spot.y,
        possession_state=BallPossessionState.DEAD,
        last_touch_player_id=world.ball.last_touch_player_id,
        last_touch_team_id=world.ball.last_touch_team_id,
    )
    updated_world = world.model_copy(
        update={
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=restart_type,
                team_id=team_id,
                spot=spot,
                taker_id=taker_id,
            ),
            "ball": dead_ball,
            "players": cleared_players,
        }
    )
    event = MatchEvent(
        event_id=f"bnd_{world.tick}_{event_type.value}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=event_type,
        team_id=team_id,
        player_id=world.ball.last_touch_player_id,
        target_player_id=taker_id,
        start_position=crossing,
        end_position=spot,
        outcome=EventOutcome.NEUTRAL,
    )
    return BoundaryCheckResult(world=updated_world, exited=True, events=(event,))


def activate_pending_restart(
    world: WorldState, place_taker: bool = False
) -> WorldState:
    """Transition STOPPAGE into KICK_OFF or RESTART once setup is ready."""
    if world.play_phase != MatchPlayPhase.STOPPAGE or world.restart is None:
        return world
    next_phase = (
        MatchPlayPhase.KICK_OFF
        if world.restart.restart_type == RestartType.KICK_OFF
        else MatchPlayPhase.RESTART
    )
    players = world.players
    if place_taker and world.restart.taker_id is not None:
        spot = world.restart.spot
        players = tuple(
            p.model_copy(update={"x": spot.x, "y": spot.y, "vx": 0.0, "vy": 0.0})
            if p.player_id == world.restart.taker_id
            else p
            for p in players
        )
    return world.model_copy(update={"play_phase": next_phase, "players": players})
