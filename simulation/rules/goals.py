"""Goal detection rules enforcing whole-ball line crossing before boundary resets."""

from pydantic import BaseModel, ConfigDict

from simulation.actions.execution import clear_pending_actions
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import GoalMouth, Pitch
from simulation.player_state import PlayerAvailability
from simulation.world_state import (
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


class GoalCheckResult(BaseModel):
    """Result of evaluating whether the whole ball crossed a goal line inside the frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    goal_scored: bool = False
    scoring_team_id: str | None = None
    events: tuple[MatchEvent, ...] = ()


def _pick_kickoff_taker(world: WorldState, team_id: str, spot: Position2D) -> str | None:
    candidates = [
        p
        for p in world.players_for_team(team_id)
        if p.availability == PlayerAvailability.AVAILABLE
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda p: (distance_2d(p.position, spot), p.player_id)).player_id


def _goal_crossing_point(
    prev_ball: BallState,
    curr_ball: BallState,
    target_x: float,
    mouth: GoalMouth,
    ball_radius_m: float,
    east_goal: bool,
) -> Position2D | None:
    if east_goal:
        if not (prev_ball.x < target_x and curr_ball.x >= target_x):
            return None
    else:
        if not (prev_ball.x > target_x and curr_ball.x <= target_x):
            return None
    dx = curr_ball.x - prev_ball.x
    if dx == 0.0:
        return None
    t = (target_x - prev_ball.x) / dx
    y_cross = prev_ball.y + t * (curr_ball.y - prev_ball.y)
    h_cross = prev_ball.height + t * (curr_ball.height - prev_ball.height)
    if not mouth.is_within_opening(y_cross, h_cross, margin_m=ball_radius_m):
        return None
    return Position2D(x=mouth.goal_line_x, y=y_cross)


def _detect_crossing_goal(
    prev_ball: BallState, curr_ball: BallState, pitch: Pitch, radius: float
) -> tuple[bool, Position2D] | None:
    east_pos = _goal_crossing_point(
        prev_ball,
        curr_ball,
        pitch.length_m + radius,
        pitch.east_goal,
        radius,
        east_goal=True,
    )
    if east_pos is not None:
        return (True, east_pos)
    west_pos = _goal_crossing_point(
        prev_ball,
        curr_ball,
        -radius,
        pitch.west_goal,
        radius,
        east_goal=False,
    )
    if west_pos is not None:
        return (False, west_pos)
    return None


def check_goal_scored(
    prev_ball: BallState,
    world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
) -> GoalCheckResult:
    """Detect whether the whole ball crossed inside the posts and below the bar."""
    if world.play_phase != MatchPlayPhase.LIVE:
        return GoalCheckResult(world=world)
    detected = _detect_crossing_goal(prev_ball, world.ball, pitch, physics.ball_radius_m)
    if detected is None:
        return GoalCheckResult(world=world)

    crossed_east, crossing_pos = detected
    home_scored = crossed_east if world.home_attacks_positive_x else not crossed_east
    scoring_team = world.home_team_id if home_scored else world.away_team_id
    conceding_team = world.away_team_id if home_scored else world.home_team_id
    home_score = world.home_score + (1 if home_scored else 0)
    away_score = world.away_score + (0 if home_scored else 1)

    taker_id = _pick_kickoff_taker(world, conceding_team, pitch.center)
    cleared_players = clear_pending_actions(world.players)
    dead_ball = BallState(
        x=pitch.center.x,
        y=pitch.center.y,
        possession_state=BallPossessionState.DEAD,
        last_touch_player_id=world.ball.last_touch_player_id,
        last_touch_team_id=world.ball.last_touch_team_id,
    )
    updated_world = world.model_copy(
        update={
            "home_score": home_score,
            "away_score": away_score,
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=RestartType.KICK_OFF,
                team_id=conceding_team,
                spot=pitch.center,
                taker_id=taker_id,
            ),
            "ball": dead_ball,
            "players": cleared_players,
        }
    )
    event = MatchEvent(
        event_id=f"goal_{world.tick}_{scoring_team}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=MatchEventType.GOAL,
        team_id=scoring_team,
        player_id=world.ball.last_touch_player_id,
        start_position=crossing_pos,
        outcome=EventOutcome.GOAL,
        metadata={"conceding_team_id": conceding_team},
    )
    return GoalCheckResult(
        world=updated_world,
        goal_scored=True,
        scoring_team_id=scoring_team,
        events=(event,),
    )
