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
    dx = target_pos.x - observer.x
    dy = target_pos.y - observer.y
    dist = math.hypot(dx, dy)
    if dist > config.sight_range_m:
        return False
    if dist < 1e-6:
        return True
    bearing = math.atan2(dy, dx)
    return abs(angle_difference(observer.facing_angle, bearing)) <= config.sight_half_angle_rad


def _segment_point_distance_xy(
    ax: float, ay: float, bx: float, by: float, px: float, py: float
) -> float:
    abx, aby = bx - ax, by - ay
    len_sq = abx * abx + aby * aby
    if len_sq < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = min(max(((px - ax) * abx + (py - ay) * aby) / len_sq, 0.0), 1.0)
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _segment_point_distance(
    a: Position2D, b: Position2D, p: Position2D
) -> float:
    return _segment_point_distance_xy(a.x, a.y, b.x, b.y, p.x, p.y)


def estimate_interception_risk(
    origin: Position2D,
    target: Position2D,
    opponents: tuple[ObservedPlayer, ...],
) -> float:
    """Estimate pass interception risk in [0, 1] using only observed opponents."""
    ox, oy, tx, ty = origin.x, origin.y, target.x, target.y
    pass_dist = math.hypot(tx - ox, ty - oy)
    if pass_dist < 1e-6:
        return 1.0
    if not opponents:
        return 0.0
    corridor = 2.0 + 0.08 * pass_dist
    inv_corridor = 1.0 / corridor
    inv_pressure = 1.0 / 6.0
    max_risk = 0.0
    for opp in opponents:
        px, py = opp.position.x, opp.position.y
        lane_dist = _segment_point_distance_xy(ox, oy, tx, ty, px, py)
        opp_dist_to_target = math.hypot(px - tx, py - ty)
        lane_risk = max(0.0, 1.0 - (lane_dist * inv_corridor))
        pressure_risk = max(0.0, 1.0 - (opp_dist_to_target * inv_pressure)) * 0.5
        risk = lane_risk + pressure_risk
        if risk >= 1.0:
            return 1.0
        if risk > max_risk:
            max_risk = risk
    return max_risk


class _TickPlayerSnapshot:
    """Lightweight internal per-tick player geometry cache avoiding repeated Pydantic builds."""

    __slots__ = ("player_id", "team_id", "role", "x", "y", "vx", "vy", "available", "sighting")

    def __init__(self, player: PlayerState) -> None:
        self.player_id = player.player_id
        self.team_id = player.team_id
        self.role = player.role
        self.x = player.x
        self.y = player.y
        self.vx = player.vx
        self.vy = player.vy
        self.available = player.availability == PlayerAvailability.AVAILABLE
        self.sighting: EntitySighting | None = None

    def get_sighting(self, tick: int) -> EntitySighting:
        if self.sighting is None:
            self.sighting = EntitySighting(
                entity_id=self.player_id,
                team_id=self.team_id,
                role=self.role,
                position=Position2D(x=self.x, y=self.y),
                velocity=Velocity2D(vx=self.vx, vy=self.vy),
                seen_tick=tick,
            )
        return self.sighting


class TickSightingCache:
    """Shared immutable per-tick geometry and frozen EntitySighting cache for one snapshot."""

    __slots__ = (
        "tick",
        "ball_x",
        "ball_y",
        "ball_height",
        "ball_vx",
        "ball_vy",
        "ball_state",
        "ball_owner_id",
        "_ball_sighting",
        "players_sorted",
        "player_by_id",
    )

    def __init__(self, world: WorldState) -> None:
        ball = world.ball
        self.tick = world.tick
        self.ball_x = ball.x
        self.ball_y = ball.y
        self.ball_height = ball.height
        self.ball_vx = ball.vx
        self.ball_vy = ball.vy
        self.ball_state = ball.possession_state
        self.ball_owner_id = ball.owner_id
        self._ball_sighting: EntitySighting | None = None
        sorted_raw = sorted(world.players, key=lambda p: p.player_id)
        self.players_sorted = tuple(_TickPlayerSnapshot(p) for p in sorted_raw)
        self.player_by_id = {p.player_id: p for p in sorted_raw}

    def get_ball_sighting(self) -> EntitySighting:
        if self._ball_sighting is None:
            self._ball_sighting = EntitySighting(
                entity_id=BALL_SIGHTING_KEY,
                position=Position2D(x=self.ball_x, y=self.ball_y),
                velocity=Velocity2D(vx=self.ball_vx, vy=self.ball_vy),
                seen_tick=self.tick,
                ball_height=self.ball_height,
                ball_possession_state=self.ball_state,
                ball_owner_id=self.ball_owner_id,
            )
        return self._ball_sighting


def _in_cone_xy(
    obs_x: float,
    obs_y: float,
    obs_cos: float,
    obs_sin: float,
    target_x: float,
    target_y: float,
    range_sq: float,
    cos_half: float,
    full_info: bool,
) -> bool:
    if full_info:
        return True
    dx = target_x - obs_x
    dy = target_y - obs_y
    dist_sq = dx * dx + dy * dy
    if dist_sq > range_sq:
        return False
    if dist_sq < 1e-12:
        return True
    if cos_half <= -1.0:
        return True
    # Exact dot-product cone check: cos(angle_diff) = (d . heading) / |d| >= cos(half_angle).
    return (dx * obs_cos + dy * obs_sin) >= math.sqrt(dist_sq) * cos_half


def _observe_ball(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    config: ObservationConfig,
    cache: TickSightingCache | None = None,
) -> ObservedBall | None:
    if cache is not None:
        bx, by = cache.ball_x, cache.ball_y
        obs_cos = math.cos(observer.facing_angle)
        obs_sin = math.sin(observer.facing_angle)
        range_sq = config.sight_range_m * config.sight_range_m
        cos_half = -1.0 if config.sight_half_angle_rad >= math.pi - 1e-12 else math.cos(config.sight_half_angle_rad)
        visible = (
            cache.ball_state == BallPossessionState.CONTROLLED
            and cache.ball_owner_id == observer.player_id
        ) or _in_cone_xy(
            observer.x, observer.y, obs_cos, obs_sin, bx, by, range_sq, cos_half, config.full_information
        )
        if visible:
            bs = cache.get_ball_sighting()
            memory.last_sightings[BALL_SIGHTING_KEY] = bs
            return ObservedBall(
                position=bs.position,
                velocity=bs.velocity,
                height=cache.ball_height,
                possession_state=cache.ball_state,
                owner_id=cache.ball_owner_id,
                is_stale=False,
                seen_tick=cache.tick,
            )
    else:
        ball = world.ball
        ball_pos = ball.position
        visible = (
            world.player_has_ball(observer.player_id)
            or is_position_in_sight_cone(observer, ball_pos, config)
        )
        if visible:
            ball_vel = Velocity2D(vx=ball.vx, vy=ball.vy)
            memory.record_sighting(
                EntitySighting(
                    entity_id=BALL_SIGHTING_KEY,
                    position=ball_pos,
                    velocity=ball_vel,
                    seen_tick=world.tick,
                    ball_height=ball.height,
                    ball_possession_state=ball.possession_state,
                    ball_owner_id=ball.owner_id,
                )
            )
            return ObservedBall(
                position=ball_pos,
                velocity=ball_vel,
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


def _observe_other_player_cached(
    obs_x: float,
    obs_y: float,
    obs_cos: float,
    obs_sin: float,
    range_sq: float,
    cos_half: float,
    full_info: bool,
    snap: _TickPlayerSnapshot,
    tick: int,
    memory: AgentMemory,
) -> ObservedPlayer | None:
    dx = snap.x - obs_x
    dy = snap.y - obs_y
    if _in_cone_xy(obs_x, obs_y, obs_cos, obs_sin, snap.x, snap.y, range_sq, cos_half, full_info):
        sighting = snap.get_sighting(tick)
        memory.last_sightings[snap.player_id] = sighting
        return ObservedPlayer(
            player_id=snap.player_id,
            team_id=snap.team_id,
            role=snap.role,
            position=sighting.position,
            velocity=sighting.velocity,
            distance_m=math.hypot(dx, dy),
            is_stale=False,
            seen_tick=tick,
        )
    cached = memory.last_sightings.get(snap.player_id)
    if cached is None or cached.team_id is None or cached.role is None:
        return None
    return ObservedPlayer(
        player_id=snap.player_id,
        team_id=cached.team_id,
        role=cached.role,
        position=cached.position,
        velocity=cached.velocity,
        distance_m=math.hypot(cached.position.x - obs_x, cached.position.y - obs_y),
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
    dx = other.x - observer.x
    dy = other.y - observer.y
    dist = math.hypot(dx, dy)
    if config.full_information or (
        dist <= config.sight_range_m
        and (
            dist < 1e-6
            or abs(angle_difference(observer.facing_angle, math.atan2(dy, dx)))
            <= config.sight_half_angle_rad
        )
    ):
        other_pos = other.position
        other_vel = other.velocity
        memory.record_sighting(
            EntitySighting(
                entity_id=other.player_id,
                team_id=other.team_id,
                role=other.role,
                position=other_pos,
                velocity=other_vel,
                seen_tick=world.tick,
            )
        )
        return ObservedPlayer(
            player_id=other.player_id,
            team_id=other.team_id,
            role=other.role,
            position=other_pos,
            velocity=other_vel,
            distance_m=dist,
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
        distance_m=math.hypot(cached.position.x - observer.x, cached.position.y - observer.y),
        is_stale=True,
        seen_tick=cached.seen_tick,
    )


def _collect_observed_players(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    config: ObservationConfig,
    cache: TickSightingCache | None = None,
) -> tuple[tuple[ObservedPlayer, ...], tuple[ObservedPlayer, ...]]:
    teammates: list[ObservedPlayer] = []
    opponents: list[ObservedPlayer] = []
    if cache is not None:
        ox, oy = observer.x, observer.y
        obs_cos = math.cos(observer.facing_angle)
        obs_sin = math.sin(observer.facing_angle)
        range_sq = config.sight_range_m * config.sight_range_m
        cos_half = -1.0 if config.sight_half_angle_rad >= math.pi - 1e-12 else math.cos(config.sight_half_angle_rad)
        full_info = config.full_information
        oid, oteam = observer.player_id, observer.team_id
        tick = cache.tick
        for snap in cache.players_sorted:
            if not snap.available or snap.player_id == oid:
                continue
            observed = _observe_other_player_cached(
                ox, oy, obs_cos, obs_sin, range_sq, cos_half, full_info, snap, tick, memory
            )
            if observed is None:
                continue
            if snap.team_id == oteam:
                teammates.append(observed)
            else:
                opponents.append(observed)
    else:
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


def update_sightings_only(
    observer: PlayerState,
    cache: TickSightingCache,
    memory: AgentMemory,
    config: ObservationConfig,
) -> None:
    """Refresh agent memory sightings on non-decision ticks without building AgentObservation."""
    sightings = memory.last_sightings
    tick = cache.tick
    expiry = config.memory_expiry_ticks
    if sightings:
        expired = [k for k, s in sightings.items() if (tick - s.seen_tick) > expiry]
        for k in expired:
            del sightings[k]
    ox, oy = observer.x, observer.y
    obs_cos = math.cos(observer.facing_angle)
    obs_sin = math.sin(observer.facing_angle)
    range_sq = config.sight_range_m * config.sight_range_m
    cos_half = -1.0 if config.sight_half_angle_rad >= math.pi - 1e-12 else math.cos(config.sight_half_angle_rad)
    full_info = config.full_information
    oid = observer.player_id
    for snap in cache.players_sorted:
        if not snap.available or snap.player_id == oid:
            continue
        if _in_cone_xy(ox, oy, obs_cos, obs_sin, snap.x, snap.y, range_sq, cos_half, full_info):
            sightings[snap.player_id] = snap.get_sighting(tick)
    if (
        cache.ball_state == BallPossessionState.CONTROLLED
        and cache.ball_owner_id == oid
    ) or _in_cone_xy(
        ox, oy, obs_cos, obs_sin, cache.ball_x, cache.ball_y, range_sq, cos_half, full_info
    ):
        sightings[BALL_SIGHTING_KEY] = cache.get_ball_sighting()


def build_agent_observation(
    observer: PlayerState,
    world: WorldState,
    memory: AgentMemory,
    pitch: Pitch,
    config: ObservationConfig,
    recent_events: tuple[MatchEvent, ...] = (),
    *,
    sighting_cache: TickSightingCache | None = None,
    compute_passing_lanes: bool = True,
) -> AgentObservation:
    """Create a sight-filtered local observation from a consistent WorldState snapshot."""
    memory.prune_expired_sightings(world.tick, config.memory_expiry_ticks)
    side = world.team_side(observer.team_id)
    own_goal = pitch.defending_goal(side, world.home_attacks_positive_x).center
    att_goal = pitch.attacking_goal(side, world.home_attacks_positive_x).center

    teammates_tuple, opponents_tuple = _collect_observed_players(
        observer, world, memory, config, cache=sighting_cache
    )
    nearby = tuple(
        opp for opp in opponents_tuple if opp.distance_m <= config.nearby_defender_radius_m
    )
    observer_pos = observer.position
    lanes = (
        tuple(
            PassingLaneEstimate(
                teammate_id=mate.player_id,
                target_position=mate.position,
                distance_m=mate.distance_m,
                interception_risk=estimate_interception_risk(
                    observer_pos, mate.position, opponents_tuple
                ),
                is_stale=mate.is_stale,
            )
            for mate in teammates_tuple
        )
        if compute_passing_lanes
        else ()
    )
    observed_ball = _observe_ball(observer, world, memory, config, cache=sighting_cache)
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
