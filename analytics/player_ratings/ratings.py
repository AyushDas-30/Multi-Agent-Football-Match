"""Explainable role-aware player ratings (§15.2)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.player_state import PlayerRole, PlayerState


class PlayerRatingBreakdown(BaseModel):
    """Multi-component player rating avoiding goals-and-assists-only scoring (§15.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    role: PlayerRole
    overall_rating: FiniteFloat = Field(ge=1.0, le=10.0)
    offensive_score: FiniteFloat
    defensive_score: FiniteFloat
    possession_score: FiniteFloat
    role_execution_score: FiniteFloat
    decision_quality_score: FiniteFloat
    data_confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    action_count: int = Field(ge=0)


def _role_weights(role: PlayerRole) -> tuple[float, float, float, float]:
    """Return (offensive, defensive, possession, role_exec) weights summing to 1.0."""
    if role == PlayerRole.GK:
        return (0.05, 0.45, 0.20, 0.30)
    if role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.LWB, PlayerRole.RWB}:
        return (0.12, 0.43, 0.25, 0.20)
    if role in {PlayerRole.CDM, PlayerRole.CM, PlayerRole.CAM, PlayerRole.LM, PlayerRole.RM}:
        return (0.22, 0.23, 0.35, 0.20)
    return (0.42, 0.13, 0.25, 0.20)


def _clamp_rating(val: float) -> float:
    return round(max(1.0, min(10.0, val)), 2)


def compute_player_ratings(
    players: Sequence[PlayerState],
    events: Sequence[MatchEvent],
    player_names: Mapping[str, str] | None = None,
    *,
    shot_xg_by_event_id: Mapping[str, float] | None = None,
    sample_confidence_by_player: Mapping[str, float] | None = None,
) -> tuple[PlayerRatingBreakdown, ...]:
    """Compute explainable [1..10] role-aware ratings across all match participants."""
    names = player_names or {}
    xg_map = shot_xg_by_event_id or {}
    conf_map = sample_confidence_by_player or {}

    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for evt in events:
        pid = evt.player_id
        if pid is None:
            continue
        bucket = stats[pid]
        bucket["actions"] += 1.0
        et = evt.event_type
        if et == MatchEventType.PASS:
            bucket["passes_att"] += 1.0
            if evt.outcome == EventOutcome.SUCCESS:
                bucket["passes_cmp"] += 1.0
            elif evt.outcome == EventOutcome.FAILED:
                bucket["bad_actions"] += 1.0
        elif et == MatchEventType.SHOT:
            bucket["shots"] += 1.0
            bucket["xg"] += xg_map.get(evt.event_id, 0.0)
            if evt.outcome in {EventOutcome.GOAL, EventOutcome.SAVED}:
                bucket["shots_on_target"] += 1.0
        elif et == MatchEventType.GOAL:
            bucket["goals"] += 1.0
        elif et == MatchEventType.SAVE:
            bucket["saves"] += 1.0
        elif et == MatchEventType.TACKLE:
            bucket["tackles"] += 1.0
        elif et == MatchEventType.INTERCEPTION:
            bucket["interceptions"] += 1.0
        elif et == MatchEventType.CLEARANCE:
            bucket["clearances"] += 1.0
        elif et == MatchEventType.DRIBBLE:
            bucket["dribbles"] += 1.0
        elif et == MatchEventType.FOUL:
            bucket["fouls"] += 1.0
            bucket["bad_actions"] += 1.0
        elif et == MatchEventType.CARD:
            bucket["bad_actions"] += 1.5 if "red" in str(evt.reason) else 0.6
        elif et == MatchEventType.OFFSIDE:
            bucket["bad_actions"] += 0.4

    ratings: list[PlayerRatingBreakdown] = []
    for player in players:
        b = stats[player.player_id]
        actions = int(b["actions"])
        pass_rate = (b["passes_cmp"] / b["passes_att"]) if b["passes_att"] > 0 else 0.5
        off_score = 0.9 * b["goals"] + 0.8 * b["xg"] + 0.25 * b["shots_on_target"] + 0.1 * b["dribbles"]
        def_score = (
            0.35 * b["tackles"]
            + 0.35 * b["interceptions"]
            + 0.15 * b["clearances"]
            + 0.55 * b["saves"]
            - 0.25 * b["fouls"]
        )
        poss_score = 0.18 * b["passes_cmp"] + 0.6 * (pass_rate - 0.5)
        if player.role == PlayerRole.GK:
            role_exec = 0.5 * b["saves"] + 0.2 * b["clearances"]
        elif player.role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.LWB, PlayerRole.RWB}:
            role_exec = 0.35 * (b["tackles"] + b["interceptions"]) + 0.15 * b["clearances"]
        elif player.role in {PlayerRole.CDM, PlayerRole.CM, PlayerRole.CAM, PlayerRole.LM, PlayerRole.RM}:
            role_exec = 0.2 * b["passes_cmp"] + 0.2 * b["interceptions"]
        else:
            role_exec = 0.7 * b["goals"] + 0.6 * b["xg"] + 0.2 * b["dribbles"]

        decision_quality = 0.0 if actions == 0 else (1.0 - (b["bad_actions"] / actions))
        w_off, w_def, w_pos, w_role = _role_weights(player.role)
        raw_delta = (
            w_off * off_score
            + w_def * def_score
            + w_pos * poss_score
            + w_role * role_exec
            + 0.6 * (decision_quality - 0.5)
        )
        # Shrink toward neutral 6.0 when few actions occurred to prevent noisy extremes.
        confidence = conf_map.get(player.player_id, min(1.0, actions / 12.0))
        effective_delta = raw_delta * (0.45 + 0.55 * confidence)
        overall = _clamp_rating(6.0 + effective_delta)
        ratings.append(
            PlayerRatingBreakdown(
                player_id=player.player_id,
                player_name=names.get(player.player_id, player.player_id),
                team_id=player.team_id,
                role=player.role,
                overall_rating=overall,
                offensive_score=round(off_score, 3),
                defensive_score=round(def_score, 3),
                possession_score=round(poss_score, 3),
                role_execution_score=round(role_exec, 3),
                decision_quality_score=round(decision_quality, 3),
                data_confidence=round(max(0.0, min(1.0, confidence)), 3),
                action_count=actions,
            )
        )
    return tuple(ratings)
