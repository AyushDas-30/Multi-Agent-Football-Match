"""Sight-cone filtered local observations and derived lane/risk estimates (Section 9.3)."""

import math

from pydantic import BaseModel, ConfigDict, Field

from agents.memory import AgentMemory, EntitySighting
from simulation.ball_state import BallPossessionState
from simulation.coordinates import (
    CanonicalAngle,
    FiniteFloat,
    Position2D,
    Velocity2D,
    angle_difference,
    angle_to_target,
    distance_2d,
)
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState

BALL_SIGHTING_KEY: str = "__ball__"


class ObservationConfig(BaseModel):
    """Perception cone, memory expiry, and derived feature thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sight_range_m: FiniteFloat = Field(default=50.0, gt=0.0)
    sight_half_angle_rad: FiniteFloat = Field(
        default=math.radians(105.0), gt=0.0, le=math.pi
    )
    memory_expiry_ticks: int = Field(default=40, ge=0)
    nearby_defender_radius_m: FiniteFloat = Field(default=12.0, gt=0.0)
    full_information: bool = False


class ObservedPlayer(BaseModel):
    """Visible or cached player state from the observer's perspective."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str
    team_id: str
    role: PlayerRole
    position: Position2D
    velocity: Velocity2D
    distance_m: FiniteFloat
    is_stale: bool = False
    seen_tick: int = Field(ge=0)


class ObservedBall(BaseModel):
    """Visible or cached ball state from the observer's perspective."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position: Position2D
    velocity: Velocity2D
    height: FiniteFloat
    possession_state: BallPossessionState
    owner_id: str | None = None
    is_stale: bool = False
    seen_tick: int = Field(ge=0)


class PassingLaneEstimate(BaseModel):
    """Derived passing option evaluation computed solely from filtered sightings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    teammate_id: str
    target_position: Position2D
    distance_m: FiniteFloat
    interception_risk: FiniteFloat = Field(ge=0.0, le=1.0)
    is_stale: bool = False


class AgentObservation(BaseModel):
    """Filtered local match observation delivered to a PlayerAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str
    team_id: str
    role: PlayerRole
    tick: int
    period: MatchPeriod
    play_phase: MatchPlayPhase
    match_minute: int
    home_score: int
    away_score: int
    home_attacks_positive_x: bool
    attacks_positive_x: bool
    own_position: Position2D
    own_velocity: Velocity2D
    facing_angle: CanonicalAngle
    stamina: FiniteFloat
    has_ball: bool
    is_restart_taker: bool
    own_goal_position: Position2D
    attacking_goal_position: Position2D
    distance_to_goal_m: FiniteFloat
    angle_to_goal_rad: CanonicalAngle
    ball: ObservedBall | None = None
    teammates: tuple[ObservedPlayer, ...] = ()
    opponents: tuple[ObservedPlayer, ...] = ()
    nearby_defenders: tuple[ObservedPlayer, ...] = ()
    passing_lanes: tuple[PassingLaneEstimate, ...] = ()
    recent_events: tuple[MatchEvent, ...] = ()


def is_position_in_sight_cone(
    observer: PlayerState,
    target_pos: Position2D,
    config: ObservationConfig,
) -> bool:
    """Return True if target_pos lies within sight_range_m and sight_half_angle_rad."""
    if config.full_information:
        return True
    dist = distance_2d(observer.position, target_pos)
    if dist > config.sight_range_m:
        return False
    if dist < 1e-6:
        return True
    bearing = angle_to_target(observer.position, target_pos)
    return abs(angle_difference(observer.facing_angle, bearing)) <= config.sight_half_angle_rad


def _segment_point_distance(
    a: Position2D, b: Position2D, p: Position2D
) -> float:
    abx, aby = b.x - a.x, b.y - a.y
    len_sq = abx * abx + aby * aby
    if len_sq < 1e-9:
        return distance_2d(a, p)
    t = min(max(((p.x - a.x) * abx + (p.y - a.y) * aby) / len_sq, 0.0), 1.0)
    proj = Position2D(x=a.x + t * abx, y=a.y + t * aby)
    return distance_2d(proj, p)


def estimate_interception_risk(
    origin: Position2D,
    target: Position2D,
    opponents: tuple[ObservedPlayer, ...],
) -> float:
    """Estimate pass interception risk in [0, 1] using only observed opponents."""
    pass_dist = distance_2d(origin, target)
    if pass_dist < 1e-6:
        return 1.0
    if not opponents:
        return 0.0
    max_risk = 0.0
    for opp in opponents:
        lane_dist = _segment_point_distance(origin, target, opp.position)
        opp_dist_to_target = distance_2d(opp.position, target)
        corridor = 2.0 + 0.08 * pass_dist
        lane_risk = max(0.0, 1.0 - (lane_dist / corridor))
        pressure_risk = max(0.0, 1.0 - (opp_dist_to_target / 6.0)) * 0.5
        max_risk = max(max_risk, min(1.0, lane_risk + pressure_risk))
    return min(1.0, max_risk)


def _observe_ball(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    config: ObservationConfig,
) -> ObservedBall | None:
    ball = world.ball
    visible = (
        world.player_has_ball(observer.player_id)
        or is_position_in_sight_cone(observer, ball.position, config)
    )
    if visible:
        memory.record_sighting(
            EntitySighting(
                entity_id=BALL_SIGHTING_KEY,
                position=ball.position,
                velocity=Velocity2D(vx=ball.vx, vy=ball.vy),
                seen_tick=world.tick,
                ball_height=ball.height,
                ball_possession_state=ball.possession_state,
                ball_owner_id=ball.owner_id,
            )
        )
        return ObservedBall(
            position=ball.position,
            velocity=Velocity2D(vx=ball.vx, vy=ball.vy),
            height=ball.height,
            possession_state=ball.possession_state,
            owner_id=ball.owner_id,
            is_stale=False,
            seen_tick=world.tick,
        )
    cached = memory.last_sightings.get(BALL_SIGHTING_KEY)
    if cached is None:
        return None
    return ObservedBall(
        position=cached.position,
        velocity=cached.velocity,
        height=cached.ball_height,
        possession_state=cached.ball_possession_state or BallPossessionState.FREE,
        owner_id=cached.ball_owner_id,
        is_stale=True,
        seen_tick=cached.seen_tick,
    )


def _observe_other_player(
    observer: PlayerState,
    other: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    config: ObservationConfig,
) -> ObservedPlayer | None:
    if is_position_in_sight_cone(observer, other.position, config):
        memory.record_sighting(
            EntitySighting(
                entity_id=other.player_id,
                team_id=other.team_id,
                role=other.role,
                position=other.position,
                velocity=other.velocity,
                seen_tick=world.tick,
            )
        )
        return ObservedPlayer(
            player_id=other.player_id,
            team_id=other.team_id,
            role=other.role,
            position=other.position,
            velocity=other.velocity,
            distance_m=distance_2d(observer.position, other.position),
            is_stale=False,
            seen_tick=world.tick,
        )
    cached = memory.last_sightings.get(other.player_id)
    if cached is None or cached.team_id is None or cached.role is None:
        return None
    return ObservedPlayer(
        player_id=other.player_id,
        team_id=cached.team_id,
        role=cached.role,
        position=cached.position,
        velocity=cached.velocity,
        distance_m=distance_2d(observer.position, cached.position),
        is_stale=True,
        seen_tick=cached.seen_tick,
    )


def _collect_observed_players(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    config: ObservationConfig,
) -> tuple[tuple[ObservedPlayer, ...], tuple[ObservedPlayer, ...]]:
    teammates: list[ObservedPlayer] = []
    opponents: list[ObservedPlayer] = []
    for other in sorted(world.players, key=lambda p: p.player_id):
        if other.player_id == observer.player_id:
            continue
        if other.availability != PlayerAvailability.AVAILABLE:
            continue
        observed = _observe_other_player(observer, other, world, memory, config)
        if observed is None:
            continue
        if observed.team_id == observer.team_id:
            teammates.append(observed)
        else:
            opponents.append(observed)
    return (
        tuple(sorted(teammates, key=lambda p: (p.distance_m, p.player_id))),
        tuple(sorted(opponents, key=lambda p: (p.distance_m, p.player_id))),
    )


def build_agent_observation(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    pitch: Pitch,
    config: ObservationConfig,
    recent_events: tuple[MatchEvent, ...] = (),
) -> AgentObservation:
    """Create a sight-filtered local observation from a consistent WorldState snapshot."""
    memory.prune_expired_sightings(world.tick, config.memory_expiry_ticks)
    side = world.team_side(observer.team_id)
    own_goal = pitch.defending_goal(side, world.home_attacks_positive_x).center
    att_goal = pitch.attacking_goal(side, world.home_attacks_positive_x).center

    teammates_tuple, opponents_tuple = _collect_observed_players(
        observer, world, memory, config
    )
    nearby = tuple(
        opp for opp in opponents_tuple if opp.distance_m <= config.nearby_defender_radius_m
    )
    lanes = tuple(
        PassingLaneEstimate(
            teammate_id=mate.player_id,
            target_position=mate.position,
            distance_m=mate.distance_m,
            interception_risk=estimate_interception_risk(
                observer.position, mate.position, opponents_tuple
            ),
            is_stale=mate.is_stale,
        )
        for mate in teammates_tuple
    )
    observed_ball = _observe_ball(observer, world, memory, config)
    is_taker = (
        world.restart is not None
        and world.restart.team_id == observer.team_id
        and world.restart.taker_id == observer.player_id
    )
    return AgentObservation(
        player_id=observer.player_id,
        team_id=observer.team_id,
        role=observer.role,
        tick=world.tick,
        period=world.clock.period,
        play_phase=world.play_phase,
        match_minute=world.clock.display_minute,
        home_score=world.home_score,
        away_score=world.away_score,
        home_attacks_positive_x=world.home_attacks_positive_x,
        attacks_positive_x=world.team_attacks_positive_x(observer.team_id),
        own_position=observer.position,
        own_velocity=observer.velocity,
        facing_angle=observer.facing_angle,
        stamina=observer.stamina,
        has_ball=world.player_has_ball(observer.player_id),
        is_restart_taker=is_taker,
        own_goal_position=own_goal,
        attacking_goal_position=att_goal,
        distance_to_goal_m=distance_2d(observer.position, att_goal),
        angle_to_goal_rad=angle_to_target(observer.position, att_goal),
        ball=observed_ball,
        teammates=teammates_tuple,
        opponents=opponents_tuple,
        nearby_defenders=nearby,
        passing_lanes=lanes,
        recent_events=recent_events[-5:],
    )
