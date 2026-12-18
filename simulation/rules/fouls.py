"""Law 12/14 fouls, yellow/red cards, free kicks, and penalty awards (§13.9, §18 Milestone 7)."""

from __future__ import annotations

from enum import Enum
import hashlib
import math

from pydantic import BaseModel, ConfigDict

from simulation.actions.execution import clear_pending_actions
from simulation.actions.schemas import ActionLifecycleState, ActionPhase, TackleAction
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig, RulesConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import (
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


class CardType(str, Enum):
    """Disciplinary sanction classifications issued on fouls."""

    YELLOW = "yellow"
    SECOND_YELLOW_RED = "second_yellow_red"
    RED = "red"


class FoulCheckResult(BaseModel):
    """Outcome of checking tackles and heavy collisions for fouls/cards/penalties."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    foul_committed: bool = False
    offending_player_id: str | None = None
    victim_player_id: str | None = None
    card_issued: CardType | None = None
    is_penalty: bool = False
    events: tuple[MatchEvent, ...] = ()


def _deterministic_foul_rolls(
    seed: int, tick: int, offender_id: str, victim_id: str
) -> tuple[float, float]:
    digest = hashlib.sha256(f"{seed}:{tick}:{offender_id}:{victim_id}".encode("utf-8")).digest()
    r_foul = int.from_bytes(digest[:8], "big") / float(1 << 64)
    r_sev = int.from_bytes(digest[8:16], "big") / float(1 << 64)
    return r_foul, r_sev


def _is_challenge_from_behind(defender: PlayerState, victim: PlayerState) -> bool:
    vx, vy = victim.vx, victim.vy
    speed = math.hypot(vx, vy)
    v_dir_x = vx / speed if speed > 0.2 else math.cos(victim.facing_angle)
    v_dir_y = vy / speed if speed > 0.2 else math.sin(victim.facing_angle)
    rel_x = victim.x - defender.x
    rel_y = victim.y - defender.y
    rel_len = math.hypot(rel_x, rel_y)
    if rel_len < 1e-6:
        return False
    return ((rel_x / rel_len) * v_dir_x + (rel_y / rel_len) * v_dir_y) > 0.35


def _detect_foul_candidate(
    world: WorldState,
    prev_world: WorldState,
    physics: PhysicsConfig,
    rules: RulesConfig,
) -> tuple[PlayerState, PlayerState, float, str] | None:
    reach_limit = physics.ball_reach_radius_m + 0.65
    for defender in sorted(world.players, key=lambda p: p.player_id):
        if defender.availability != PlayerAvailability.AVAILABLE:
            continue
        state = defender.action_state
        if state.phase == ActionPhase.EXECUTING and isinstance(state.action, TackleAction):
            victim = world.get_player(state.action.target_player_id)
            if (
                victim is not None
                and victim.availability == PlayerAvailability.AVAILABLE
                and victim.team_id != defender.team_id
                and world.ball.owner_id != defender.player_id
                and distance_2d(defender.position, victim.position) <= reach_limit
            ):
                ball_dist = distance_2d(defender.position, world.ball.position)
                if ball_dist > physics.ball_reach_radius_m + 0.35:
                    return defender, victim, rules.tackle_miss_ball_foul_prob, "late_tackle"
                if _is_challenge_from_behind(defender, victim):
                    return defender, victim, rules.tackle_from_behind_foul_prob, "tackle_from_behind"
                return defender, victim, rules.tackle_foul_base_prob, "careless_tackle"

    collision_dist = (2.0 * physics.player_radius_m) + 0.15
    owner_id = prev_world.ball.owner_id or world.ball.owner_id
    if owner_id is not None:
        victim = world.get_player(owner_id)
        if victim is not None and victim.availability == PlayerAvailability.AVAILABLE:
            for defender in sorted(world.players, key=lambda p: p.player_id):
                if (
                    defender.availability == PlayerAvailability.AVAILABLE
                    and defender.team_id != victim.team_id
                    and distance_2d(defender.position, victim.position) <= collision_dist
                ):
                    rel_speed = math.hypot(defender.vx - victim.vx, defender.vy - victim.vy)
                    if rel_speed >= rules.high_speed_collision_foul_mps:
                        return defender, victim, rules.tackle_from_behind_foul_prob, "reckless_collision"
    return None


def _pick_foul_restart_taker(
    world: WorldState,
    attacking_team_id: str,
    spot: Position2D,
    *,
    is_penalty: bool,
) -> str | None:
    avail = [
        p
        for p in world.players_for_team(attacking_team_id)
        if p.availability == PlayerAvailability.AVAILABLE
    ]
    if not avail:
        return None
    if is_penalty:
        return min(
            avail,
            key=lambda p: (
                0 if p.role in {PlayerRole.ST, PlayerRole.CF} else (1 if p.role != PlayerRole.GK else 2),
                distance_2d(p.position, spot),
                p.player_id,
            ),
        ).player_id
    return min(avail, key=lambda p: (distance_2d(p.position, spot), p.player_id)).player_id


def check_fouls_and_cards(
    world: WorldState,
    prev_world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
    rules: RulesConfig,
    seed: int,
) -> FoulCheckResult:
    """Evaluate active tackles and collisions for fouls, cards, free kicks, and penalties."""
    if world.play_phase != MatchPlayPhase.LIVE or not rules.enable_fouls_and_cards:
        return FoulCheckResult(world=world)

    candidate = _detect_foul_candidate(world, prev_world, physics, rules)
    if candidate is None:
        return FoulCheckResult(world=world)

    defender, victim, foul_prob, foul_reason = candidate
    r_foul, r_sev = _deterministic_foul_rolls(seed, world.tick, defender.player_id, victim.player_id)
    if r_foul >= foul_prob:
        return FoulCheckResult(world=world)

    sev_score = min(0.999, r_sev + (0.15 if foul_reason in {"tackle_from_behind", "reckless_collision"} else 0.0))
    card: CardType | None = None
    new_yellows = defender.yellow_cards
    new_red = defender.red_card
    new_avail = defender.availability
    if sev_score >= rules.red_card_severity_threshold:
        card = CardType.RED
        new_red = True
        new_avail = PlayerAvailability.SENT_OFF
    elif sev_score >= rules.yellow_card_severity_threshold:
        new_yellows = min(2, defender.yellow_cards + 1)
        if new_yellows >= 2:
            card = CardType.SECOND_YELLOW_RED
            new_red = True
            new_avail = PlayerAvailability.SENT_OFF
        else:
            card = CardType.YELLOW

    def_side = world.team_side(defender.team_id)
    def_box = pitch.defending_penalty_area(def_side, world.home_attacks_positive_x)
    foul_spot = pitch.clamp_position(victim.position, margin_m=0.5)
    is_penalty = rules.enable_penalties and def_box.contains(foul_spot)
    if is_penalty:
        attacks_pos = world.team_attacks_positive_x(defender.team_id)
        spot = pitch.west_penalty_spot if attacks_pos else pitch.east_penalty_spot
        restart_type = RestartType.PENALTY
        restart_evt_type = MatchEventType.PENALTY_KICK
    else:
        spot = foul_spot
        restart_type = RestartType.FREE_KICK
        restart_evt_type = MatchEventType.FREE_KICK

    taker_id = _pick_foul_restart_taker(world, victim.team_id, spot, is_penalty=is_penalty)
    cleared_players = clear_pending_actions(world.players)
    updated_players = tuple(
        p.model_copy(
            update={
                "yellow_cards": new_yellows,
                "red_card": new_red,
                "availability": new_avail,
                "vx": 0.0 if new_avail == PlayerAvailability.SENT_OFF else p.vx,
                "vy": 0.0 if new_avail == PlayerAvailability.SENT_OFF else p.vy,
                "action_state": ActionLifecycleState(),
            }
        )
        if p.player_id == defender.player_id
        else p
        for p in cleared_players
    )
    dead_ball = BallState(
        x=spot.x,
        y=spot.y,
        possession_state=BallPossessionState.DEAD,
        last_touch_player_id=victim.player_id,
        last_touch_team_id=victim.team_id,
    )
    updated_world = world.model_copy(
        update={
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=restart_type,
                team_id=victim.team_id,
                spot=spot,
                taker_id=taker_id,
            ),
            "ball": dead_ball,
            "players": updated_players,
            "pending_offside": None,
        }
    )

    events: list[MatchEvent] = [
        MatchEvent(
            event_id=f"foul_{world.tick}_{defender.player_id}",
            tick=world.tick,
            match_time_seconds=world.simulation_time_seconds,
            period=world.clock.period,
            event_type=MatchEventType.FOUL,
            team_id=defender.team_id,
            player_id=defender.player_id,
            target_player_id=victim.player_id,
            start_position=foul_spot,
            end_position=spot,
            outcome=EventOutcome.FAILED,
            reason=foul_reason,
            metadata={"is_penalty": is_penalty},
        )
    ]
    if card is not None:
        events.append(
            MatchEvent(
                event_id=f"card_{world.tick}_{defender.player_id}",
                tick=world.tick,
                match_time_seconds=world.simulation_time_seconds,
                period=world.clock.period,
                event_type=MatchEventType.CARD,
                team_id=defender.team_id,
                player_id=defender.player_id,
                start_position=foul_spot,
                outcome=EventOutcome.FAILED if new_avail == PlayerAvailability.SENT_OFF else EventOutcome.NEUTRAL,
                reason=card.value,
                metadata={"card_type": card.value, "sent_off": new_avail == PlayerAvailability.SENT_OFF},
            )
        )
    events.append(
        MatchEvent(
            event_id=f"rst_foul_{world.tick}_{victim.team_id}",
            tick=world.tick,
            match_time_seconds=world.simulation_time_seconds,
            period=world.clock.period,
            event_type=restart_evt_type,
            team_id=victim.team_id,
            player_id=taker_id,
            start_position=spot,
            outcome=EventOutcome.NEUTRAL,
            reason=foul_reason,
        )
    )
    return FoulCheckResult(
        world=updated_world,
        foul_committed=True,
        offending_player_id=defender.player_id,
        victim_player_id=victim.player_id,
        card_issued=card,
        is_penalty=is_penalty,
        events=tuple(events),
    )
