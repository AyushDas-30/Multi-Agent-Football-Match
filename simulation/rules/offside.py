"""Law 11 offside detection and indirect free-kick restart enforcement (§5, §13.9, §19.3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from simulation.actions.execution import clear_pending_actions
from simulation.ball_state import BallPossessionState, BallState
from simulation.coordinates import Position2D, distance_2d, world_to_attacking_frame
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.physics.possession import BallContactRecord
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState
from simulation.world_state import (
    MatchPlayPhase,
    PendingOffsideState,
    RestartState,
    RestartType,
    WorldState,
)

_NON_OFFSIDE_RESTARTS = frozenset(
    {RestartType.GOAL_KICK, RestartType.THROW_IN, RestartType.CORNER_KICK, RestartType.KICK_OFF}
)


class OffsideCheckResult(BaseModel):
    """Result of evaluating active offside involvement against PendingOffsideState."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    offside_called: bool = False
    offender_id: str | None = None
    events: tuple[MatchEvent, ...] = ()


def compute_offside_line_x(
    attack_team_id: str,
    world: WorldState,
    pitch: Pitch,
) -> float:
    """Compute offside threshold x-coordinate in attack_team_id's attacking frame."""
    attacks_pos = world.team_attacks_positive_x(attack_team_id)
    ball_att_x = world_to_attacking_frame(
        world.ball.position, attacks_pos, pitch.length_m, pitch.width_m
    ).x
    defenders = [
        p
        for p in world.players
        if p.team_id != attack_team_id and p.availability == PlayerAvailability.AVAILABLE
    ]
    def_xs = sorted(
        (
            world_to_attacking_frame(p.position, attacks_pos, pitch.length_m, pitch.width_m).x
            for p in defenders
        ),
        reverse=True,
    )
    second_last_x = def_xs[1] if len(def_xs) >= 2 else (def_xs[0] if def_xs else pitch.halfway_x)
    return max(pitch.halfway_x, ball_att_x, second_last_x)


def is_player_in_offside_position(
    player: PlayerState,
    offside_line_att_x: float,
    attacks_positive_x: bool,
    pitch: Pitch,
    *,
    margin_m: float = 0.05,
) -> bool:
    """Return True if player stands strictly ahead of the offside line in opponent's half."""
    att_x = world_to_attacking_frame(
        player.position, attacks_positive_x, pitch.length_m, pitch.width_m
    ).x
    return att_x > max(pitch.halfway_x, offside_line_att_x) + margin_m


def evaluate_pass_offside_candidates(
    pre_kick_world: WorldState,
    kick_event: MatchEvent,
    pitch: Pitch,
    *,
    margin_m: float = 0.05,
) -> PendingOffsideState | None:
    """Capture attacking teammates in offside positions when an open-play kick occurs."""
    if kick_event.player_id is None or kick_event.team_id is None:
        return None
    if pre_kick_world.play_phase != MatchPlayPhase.LIVE:
        if (
            pre_kick_world.restart is not None
            and pre_kick_world.restart.restart_type in _NON_OFFSIDE_RESTARTS
        ):
            return None

    team_id = kick_event.team_id
    attacks_pos = pre_kick_world.team_attacks_positive_x(team_id)
    line_x = compute_offside_line_x(team_id, pre_kick_world, pitch)
    candidates = tuple(
        sorted(
            p.player_id
            for p in pre_kick_world.players_for_team(team_id)
            if p.player_id != kick_event.player_id
            and p.availability == PlayerAvailability.AVAILABLE
            and is_player_in_offside_position(p, line_x, attacks_pos, pitch, margin_m=margin_m)
        )
    )
    if not candidates:
        return None
    return PendingOffsideState(
        passer_id=kick_event.player_id,
        team_id=team_id,
        origin_tick=kick_event.tick,
        offside_candidate_ids=candidates,
        offside_line_x_m=line_x,
    )


def _select_free_kick_taker(
    world: WorldState, defending_team_id: str, spot: Position2D
) -> str | None:
    avail = [
        p
        for p in world.players_for_team(defending_team_id)
        if p.availability == PlayerAvailability.AVAILABLE
    ]
    if not avail:
        return None
    return min(avail, key=lambda p: (distance_2d(p.position, spot), p.player_id)).player_id


def check_offside(
    world: WorldState,
    contacts: tuple[BallContactRecord, ...],
    pitch: Pitch,
) -> OffsideCheckResult:
    """Trigger offside stoppage + defending free kick when an offside attacker becomes active."""
    pending = world.pending_offside
    if pending is None:
        return OffsideCheckResult(world=world)
    if world.play_phase != MatchPlayPhase.LIVE or world.ball.possession_state == BallPossessionState.DEAD:
        return OffsideCheckResult(world=world.model_copy(update={"pending_offside": None}))
    if world.ball.last_touch_team_id != pending.team_id:
        return OffsideCheckResult(world=world.model_copy(update={"pending_offside": None}))

    offender_id: str | None = None
    candidate_set = set(pending.offside_candidate_ids)
    if world.ball.owner_id in candidate_set:
        offender_id = world.ball.owner_id
    else:
        for contact in contacts:
            if contact.player_id in candidate_set:
                offender_id = contact.player_id
                break

    if offender_id is None:
        if world.ball.owner_id is not None:
            owner = world.get_player(world.ball.owner_id)
            if owner is not None and owner.player_id != pending.passer_id:
                return OffsideCheckResult(world=world.model_copy(update={"pending_offside": None}))
        return OffsideCheckResult(world=world)

    offender = world.get_player(offender_id)
    spot = pitch.clamp_position(offender.position if offender is not None else world.ball.position, margin_m=0.5)
    defending_team = world.away_team_id if pending.team_id == world.home_team_id else world.home_team_id
    taker_id = _select_free_kick_taker(world, defending_team, spot)
    cleared_players = clear_pending_actions(world.players)
    dead_ball = BallState(
        x=spot.x,
        y=spot.y,
        possession_state=BallPossessionState.DEAD,
        last_touch_player_id=offender_id,
        last_touch_team_id=pending.team_id,
    )
    updated_world = world.model_copy(
        update={
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=RestartType.FREE_KICK,
                team_id=defending_team,
                spot=spot,
                taker_id=taker_id,
            ),
            "ball": dead_ball,
            "players": cleared_players,
            "pending_offside": None,
        }
    )
    events = (
        MatchEvent(
            event_id=f"offside_{world.tick}_{offender_id}",
            tick=world.tick,
            match_time_seconds=world.simulation_time_seconds,
            period=world.clock.period,
            event_type=MatchEventType.OFFSIDE,
            team_id=pending.team_id,
            player_id=offender_id,
            start_position=spot,
            outcome=EventOutcome.FAILED,
            reason="offside_active_involvement",
            metadata={"offside_line_x_m": round(pending.offside_line_x_m, 3)},
        ),
        MatchEvent(
            event_id=f"fk_offside_{world.tick}_{defending_team}",
            tick=world.tick,
            match_time_seconds=world.simulation_time_seconds,
            period=world.clock.period,
            event_type=MatchEventType.FREE_KICK,
            team_id=defending_team,
            player_id=taker_id,
            start_position=spot,
            outcome=EventOutcome.NEUTRAL,
            reason="offside",
        ),
    )
    return OffsideCheckResult(
        world=updated_world,
        offside_called=True,
        offender_id=offender_id,
        events=events,
    )
