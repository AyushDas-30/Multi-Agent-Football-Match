"""Law 3 player substitutions and fatigue-triggered squad swaps (§13.9 #12, §18 Milestone 7)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from simulation.actions.schemas import ActionLifecycleState
from simulation.ball_state import BallPossessionState
from simulation.config import RulesConfig
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState


class SubstitutionResult(BaseModel):
    """Outcome of validating and applying one or more team substitutions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    substituted: bool = False
    swapped_pairs: tuple[tuple[str, str], ...] = ()
    events: tuple[MatchEvent, ...] = ()


def _role_group(role: PlayerRole) -> str:
    if role == PlayerRole.GK:
        return "GK"
    if role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.LWB, PlayerRole.RWB}:
        return "DEF"
    if role in {PlayerRole.CDM, PlayerRole.CM, PlayerRole.CAM, PlayerRole.LM, PlayerRole.RM}:
        return "MID"
    return "FWD"


def can_substitute(
    world: WorldState,
    team_id: str,
    player_out_id: str,
    player_in_id: str,
    *,
    max_substitutions: int = 5,
    allow_live: bool = False,
) -> str | None:
    """Return a validation error reason if substitution is disallowed, else None."""
    if world.play_phase == MatchPlayPhase.FULL_TIME:
        return "match_full_time"
    if not allow_live and world.play_phase == MatchPlayPhase.LIVE and world.clock.period != MatchPeriod.HALF_TIME:
        return "substitution_requires_stoppage"
    used = world.substitutions_used.get(team_id, 0)
    if used >= max_substitutions:
        return "substitution_quota_exhausted"

    p_out = world.get_player(player_out_id)
    if p_out is None or p_out.team_id != team_id:
        return "player_out_not_on_pitch"
    if p_out.availability not in {PlayerAvailability.AVAILABLE, PlayerAvailability.INJURED}:
        return "player_out_ineligible"

    bench = world.bench_players.get(team_id, ())
    p_in = next((b for b in bench if b.player_id == player_in_id), None)
    if p_in is None or p_in.availability != PlayerAvailability.AVAILABLE:
        return "player_in_unavailable"
    return None


def apply_substitution(
    world: WorldState,
    team_id: str,
    player_out_id: str,
    player_in_id: str,
    *,
    max_substitutions: int = 5,
    allow_live: bool = False,
    reason: str = "tactical_substitution",
) -> SubstitutionResult:
    """Swap an on-pitch player with an eligible bench player cleanly preserving <= 22 slots."""
    err = can_substitute(
        world,
        team_id,
        player_out_id,
        player_in_id,
        max_substitutions=max_substitutions,
        allow_live=allow_live,
    )
    if err is not None:
        raise ValueError(f"Illegal substitution ({team_id} {player_out_id}->{player_in_id}): {err}")

    p_out = world.get_player(player_out_id)
    assert p_out is not None
    bench = world.bench_players[team_id]
    p_in = next(b for b in bench if b.player_id == player_in_id)

    entering = p_in.model_copy(
        update={
            "x": p_out.x,
            "y": p_out.y,
            "vx": 0.0,
            "vy": 0.0,
            "facing_angle": p_out.facing_angle,
            "availability": PlayerAvailability.AVAILABLE,
            "action_state": ActionLifecycleState(),
        }
    )
    exiting = p_out.model_copy(
        update={
            "vx": 0.0,
            "vy": 0.0,
            "availability": PlayerAvailability.SUBSTITUTED,
            "action_state": ActionLifecycleState(),
        }
    )
    new_players = tuple(
        entering if p.player_id == player_out_id else p for p in world.players
    )
    new_bench = dict(world.bench_players)
    new_bench[team_id] = tuple(b for b in bench if b.player_id != player_in_id)
    new_subbed = dict(world.substituted_players)
    new_subbed[team_id] = new_subbed.get(team_id, ()) + (exiting,)
    new_used = dict(world.substitutions_used)
    new_used[team_id] = new_used.get(team_id, 0) + 1

    new_restart = world.restart
    if new_restart is not None and new_restart.taker_id == player_out_id:
        new_restart = new_restart.model_copy(update={"taker_id": player_in_id})
    new_ball = world.ball
    if new_ball.owner_id == player_out_id:
        new_ball = new_ball.model_copy(
            update={"possession_state": BallPossessionState.FREE, "owner_id": None}
        )

    updated = world.model_copy(
        update={
            "players": new_players,
            "bench_players": new_bench,
            "substituted_players": new_subbed,
            "substitutions_used": new_used,
            "restart": new_restart,
            "ball": new_ball,
        }
    )
    evt = MatchEvent(
        event_id=f"sub_{world.tick}_{team_id}_{player_out_id}_{player_in_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=MatchEventType.SUBSTITUTION,
        team_id=team_id,
        player_id=player_out_id,
        target_player_id=player_in_id,
        start_position=p_out.position,
        outcome=EventOutcome.SUCCESS,
        reason=reason,
    )
    return SubstitutionResult(
        world=updated,
        substituted=True,
        swapped_pairs=((player_out_id, player_in_id),),
        events=(evt,),
    )


def _pick_bench_replacement(
    bench: tuple[PlayerState, ...],
    out_role: PlayerRole,
) -> PlayerState | None:
    avail = [b for b in bench if b.availability == PlayerAvailability.AVAILABLE]
    if not avail:
        return None
    target_group = _role_group(out_role)
    for pred in (
        lambda b: b.role == out_role,
        lambda b: _role_group(b.role) == target_group and (b.role != PlayerRole.GK or out_role == PlayerRole.GK),
        lambda b: b.role != PlayerRole.GK,
    ):
        matches = [b for b in avail if pred(b)]
        if matches:
            return max(matches, key=lambda b: (b.stamina, b.player_id))
    return None


def check_automatic_substitutions(
    world: WorldState,
    rules: RulesConfig,
) -> SubstitutionResult:
    """Automatically substitute exhausted/injured players at stoppages when bench players exist."""
    if not rules.enable_substitutions or world.play_phase == MatchPlayPhase.FULL_TIME:
        return SubstitutionResult(world=world)
    if world.play_phase == MatchPlayPhase.LIVE and world.clock.period != MatchPeriod.HALF_TIME:
        return SubstitutionResult(world=world)

    working = world
    swaps: list[tuple[str, str]] = []
    events: list[MatchEvent] = []
    for team_id in (world.home_team_id, world.away_team_id):
        bench = working.bench_players.get(team_id, ())
        if not bench or working.substitutions_used.get(team_id, 0) >= rules.max_substitutions_per_team:
            continue
        injured = [
            p
            for p in working.players_for_team(team_id)
            if p.availability == PlayerAvailability.INJURED
        ]
        tired = [
            p
            for p in working.players_for_team(team_id)
            if p.availability == PlayerAvailability.AVAILABLE
            and p.role != PlayerRole.GK
            and p.stamina < rules.auto_sub_stamina_threshold
        ]
        candidates = injured or tired
        if not candidates:
            continue
        out_p = min(candidates, key=lambda p: (p.stamina, p.player_id))
        in_p = _pick_bench_replacement(bench, out_p.role)
        if in_p is None:
            continue
        sub_res = apply_substitution(
            working,
            team_id,
            out_p.player_id,
            in_p.player_id,
            max_substitutions=rules.max_substitutions_per_team,
            reason="injury" if out_p.availability == PlayerAvailability.INJURED else "fatigue",
        )
        working = sub_res.world
        swaps.extend(sub_res.swapped_pairs)
        events.extend(sub_res.events)

    return SubstitutionResult(
        world=working,
        substituted=bool(swaps),
        swapped_pairs=tuple(swaps),
        events=tuple(events),
    )
