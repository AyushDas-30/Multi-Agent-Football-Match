"""Authoritative ball possession, swept contact ordering, tie-breaks, and deflections."""

from dataclasses import dataclass
from enum import Enum
import hashlib
import math

from pydantic import BaseModel, ConfigDict

from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import distance_2d
from simulation.physics.ball import step_ball_physics, sync_controlled_ball
from simulation.physics.collisions import swept_ball_player_contact_time
from simulation.player_state import PlayerAvailability, PlayerState

CONTACT_EPSILON: float = 1e-9


class ContactOutcome(str, Enum):
    """Result recorded when a player interacts with or loses the ball."""

    CONTROLLED = "controlled"
    DEFLECTED = "deflected"
    CONTESTED = "contested"
    LOST_CONTROL = "lost_control"


class BallContactRecord(BaseModel):
    """Structured trace of one contact or possession transition within a tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick: int
    time_of_impact_s: float
    player_id: str | None = None
    team_id: str | None = None
    outcome: ContactOutcome
    reach_distance_m: float | None = None
    relative_speed_mps: float | None = None


class PossessionResolutionResult(BaseModel):
    """Updated authoritative ball state and ordered contact records for one tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ball: BallState
    contacts: tuple[BallContactRecord, ...] = ()


@dataclass(frozen=True)
class _ContactCandidate:
    time_of_impact: float
    reach_distance: float
    player: PlayerState


def _is_player_eligible(
    player: PlayerState,
    ball: BallState,
    tick: int,
    cooldown_ticks: int,
    excluded_ids: set[str],
) -> bool:
    if player.availability != PlayerAvailability.AVAILABLE:
        return False
    if player.player_id in excluded_ids:
        return False
    if ball.possession_state != BallPossessionState.IN_FLIGHT:
        return True
    if ball.action_origin is None:
        return True
    if player.player_id != ball.action_origin.player_id:
        return True
    return (tick - ball.action_origin.origin_tick) > cooldown_ticks


def _seeded_draw_winner(
    candidates: list[_ContactCandidate], seed: int, tick: int
) -> _ContactCandidate:
    ordered = sorted(candidates, key=lambda item: item.player.player_id)
    if len(ordered) == 1:
        return ordered[0]
    ids_token = ",".join(item.player.player_id for item in ordered)
    digest = hashlib.sha256(f"{seed}:{tick}:{ids_token}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(ordered)
    return ordered[index]


def _select_earliest_contact(
    candidates: list[_ContactCandidate], seed: int, tick: int
) -> _ContactCandidate:
    min_time = min(c.time_of_impact for c in candidates)
    earliest = [c for c in candidates if abs(c.time_of_impact - min_time) <= CONTACT_EPSILON]
    min_dist = min(c.reach_distance for c in earliest)
    tied = [c for c in earliest if abs(c.reach_distance - min_dist) <= CONTACT_EPSILON]
    return _seeded_draw_winner(tied, seed, tick)


def _advance_player(player: PlayerState, dt: float) -> PlayerState:
    if dt <= 0.0:
        return player
    return player.model_copy(
        update={"x": player.x + player.vx * dt, "y": player.y + player.vy * dt}
    )


def _find_candidates(
    ball: BallState,
    players: tuple[PlayerState, ...],
    physics: PhysicsConfig,
    dt: float,
    tick: int,
    excluded_ids: set[str],
) -> list[_ContactCandidate]:
    candidates: list[_ContactCandidate] = []
    for player in players:
        if not _is_player_eligible(
            player, ball, tick, physics.self_reclaim_cooldown_ticks, excluded_ids
        ):
            continue
        t_hit = swept_ball_player_contact_time(
            ball.position_3d,
            ball.velocity,
            player.position,
            player.velocity,
            physics.ball_reach_radius_m,
            physics.ball_reach_height_m,
            physics.gravity_mps2,
            dt,
        )
        if t_hit is None:
            continue
        ball_at_hit = step_ball_physics(ball, physics, t_hit) if t_hit > 0.0 else ball
        player_at_hit = _advance_player(player, t_hit)
        dist = distance_2d(ball_at_hit.position, player_at_hit.position)
        candidates.append(_ContactCandidate(t_hit, dist, player))
    return candidates


def _apply_deflection(
    ball_hit: BallState, player_hit: PlayerState, physics: PhysicsConfig
) -> BallState:
    dx = ball_hit.x - player_hit.x
    dy = ball_hit.y - player_hit.y
    dist = math.hypot(dx, dy)
    if dist > 1e-9:
        nx, ny = dx / dist, dy / dist
    else:
        speed = ball_hit.ground_speed_mps
        nx, ny = (-ball_hit.vx / speed, -ball_hit.vy / speed) if speed > 1e-9 else (1.0, 0.0)
    rvx = ball_hit.vx - player_hit.vx
    rvy = ball_hit.vy - player_hit.vy
    rv_n = rvx * nx + rvy * ny
    if rv_n < 0.0:
        impulse = (1.0 + physics.deflection_restitution) * rv_n
        new_vx = player_hit.vx + (rvx - impulse * nx)
        new_vy = player_hit.vy + (rvy - impulse * ny)
    else:
        new_vx, new_vy = ball_hit.vx, ball_hit.vy
    return ball_hit.model_copy(
        update={
            "vx": new_vx,
            "vy": new_vy,
            "vz": ball_hit.vz * physics.deflection_restitution,
            "possession_state": BallPossessionState.FREE,
            "owner_id": None,
            "last_touch_player_id": player_hit.player_id,
            "last_touch_team_id": player_hit.team_id,
            "action_origin": None,
        }
    )


def _lost_control_result(
    ball: BallState,
    tick: int,
    player_id: str | None,
    team_id: str | None = None,
    reach_distance: float | None = None,
) -> PossessionResolutionResult:
    lost = ball.model_copy(
        update={"possession_state": BallPossessionState.FREE, "owner_id": None}
    )
    record = BallContactRecord(
        tick=tick,
        time_of_impact_s=0.0,
        player_id=player_id,
        team_id=team_id,
        outcome=ContactOutcome.LOST_CONTROL,
        reach_distance_m=reach_distance,
    )
    return PossessionResolutionResult(ball=lost, contacts=(record,))


def _resolve_controlled_ball(
    ball: BallState,
    players: tuple[PlayerState, ...],
    physics: PhysicsConfig,
    tick: int,
) -> PossessionResolutionResult:
    owner = next((p for p in players if p.player_id == ball.owner_id), None)
    if owner is None or owner.availability != PlayerAvailability.AVAILABLE:
        return _lost_control_result(ball, tick, ball.owner_id)

    owner_dist = distance_2d(ball.position, owner.position)
    if owner_dist > physics.ball_reach_radius_m or ball.height > physics.ball_reach_height_m:
        return _lost_control_result(ball, tick, owner.player_id, owner.team_id, owner_dist)

    challengers = sorted(
        (
            p
            for p in players
            if p.availability == PlayerAvailability.AVAILABLE
            and p.team_id != owner.team_id
            and distance_2d(ball.position, p.position) <= physics.ball_reach_radius_m
            and ball.height <= physics.ball_reach_height_m
        ),
        key=lambda p: (distance_2d(ball.position, p.position), p.player_id),
    )
    if challengers:
        contested = ball.model_copy(
            update={"possession_state": BallPossessionState.CONTESTED, "owner_id": None}
        )
        first = challengers[0]
        record = _record_contact(
            tick, 0.0, first, ContactOutcome.CONTESTED,
            distance_2d(ball.position, first.position), 0.0,
        )
        return PossessionResolutionResult(ball=contested, contacts=(record,))

    return PossessionResolutionResult(ball=ball)


def _award_control(
    ball_hit: BallState,
    winner_end: PlayerState,
    physics: PhysicsConfig,
) -> BallState:
    controlled = ball_hit.model_copy(
        update={
            "possession_state": BallPossessionState.CONTROLLED,
            "owner_id": winner_end.player_id,
            "last_touch_player_id": winner_end.player_id,
            "last_touch_team_id": winner_end.team_id,
            "action_origin": None,
        }
    )
    return sync_controlled_ball(controlled, winner_end, physics.ball_carry_offset_m)


def _relative_speed(ball: BallState, player: PlayerState) -> float:
    return math.sqrt(
        (ball.vx - player.vx) ** 2 + (ball.vy - player.vy) ** 2 + ball.vz**2
    )


def _record_contact(
    tick: int,
    impact_time: float,
    player: PlayerState,
    outcome: ContactOutcome,
    reach_distance: float,
    rel_speed: float,
) -> BallContactRecord:
    return BallContactRecord(
        tick=tick,
        time_of_impact_s=impact_time,
        player_id=player.player_id,
        team_id=player.team_id,
        outcome=outcome,
        reach_distance_m=reach_distance,
        relative_speed_mps=rel_speed,
    )


def _resolve_live_ball(
    ball: BallState,
    end_players: tuple[PlayerState, ...],
    start_ball: BallState,
    start_players: tuple[PlayerState, ...],
    physics: PhysicsConfig,
    dt: float,
    seed: int,
    tick: int,
) -> PossessionResolutionResult:
    active_ball, active_players = start_ball, start_players
    rem_dt, elapsed = dt, 0.0
    excluded: set[str] = set()
    contacts: list[BallContactRecord] = []
    end_by_id = {p.player_id: p for p in end_players}

    while rem_dt > 0.0:
        candidates = _find_candidates(
            active_ball, active_players, physics, rem_dt, tick, excluded
        )
        if not candidates:
            final_ball = step_ball_physics(active_ball, physics, rem_dt) if contacts else ball
            return PossessionResolutionResult(ball=final_ball, contacts=tuple(contacts))

        winner = _select_earliest_contact(candidates, seed, tick)
        t_hit = winner.time_of_impact
        ball_hit = step_ball_physics(active_ball, physics, t_hit) if t_hit > 0.0 else active_ball
        player_hit = _advance_player(winner.player, t_hit)
        rel_speed = _relative_speed(ball_hit, player_hit)
        impact_time = elapsed + t_hit

        if rel_speed <= physics.first_touch_speed_limit_mps:
            winner_end = end_by_id.get(player_hit.player_id) or _advance_player(
                player_hit, rem_dt - t_hit
            )
            controlled = _award_control(ball_hit, winner_end, physics)
            contacts.append(
                _record_contact(
                    tick, impact_time, winner_end, ContactOutcome.CONTROLLED,
                    winner.reach_distance, rel_speed,
                )
            )
            return PossessionResolutionResult(ball=controlled, contacts=tuple(contacts))

        active_ball = _apply_deflection(ball_hit, player_hit, physics)
        contacts.append(
            _record_contact(
                tick, impact_time, player_hit, ContactOutcome.DEFLECTED,
                winner.reach_distance, rel_speed,
            )
        )
        excluded.add(player_hit.player_id)
        elapsed, rem_dt = impact_time, rem_dt - t_hit
        active_players = tuple(_advance_player(p, t_hit) for p in active_players)

    return PossessionResolutionResult(ball=active_ball, contacts=tuple(contacts))


def resolve_possession(
    ball: BallState,
    players: tuple[PlayerState, ...],
    physics: PhysicsConfig,
    dt: float,
    seed: int = 0,
    tick: int = 0,
    pre_step_ball: BallState | None = None,
    pre_step_players: tuple[PlayerState, ...] | None = None,
) -> PossessionResolutionResult:
    """Resolve ball possession changes, contests, and high-speed deflections for one tick."""
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if ball.possession_state == BallPossessionState.DEAD:
        return PossessionResolutionResult(ball=ball)
    if ball.possession_state == BallPossessionState.CONTROLLED:
        return _resolve_controlled_ball(ball, players, physics, tick)

    start_ball = pre_step_ball if pre_step_ball is not None else ball
    start_players = pre_step_players if pre_step_players is not None else players
    return _resolve_live_ball(
        ball=ball,
        end_players=players,
        start_ball=start_ball,
        start_players=start_players,
        physics=physics,
        dt=dt,
        seed=seed,
        tick=tick,
    )
