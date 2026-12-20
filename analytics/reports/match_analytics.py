"""End-to-end match analytics report aggregator consuming authoritative state/events (§15)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from analytics.heatmaps.generator import HeatmapGrid, compute_team_heatmap
from analytics.passing_networks.network import TeamPassingNetwork, build_passing_network
from analytics.player_ratings.ratings import PlayerRatingBreakdown, compute_player_ratings
from analytics.xg.model import LogisticXGModel, extract_shot_features, load_or_fit_default_xg_model
from analytics.xg.schemas import XGModelMetadata
from simulation.coordinates import FiniteFloat, distance_2d
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import WorldState


class ShotMapPoint(BaseModel):
    """Single shot entry for shot maps and xG/xA tables (§15)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    tick: int = Field(ge=0)
    team_id: str
    player_id: str | None
    x_m: FiniteFloat
    y_m: FiniteFloat
    outcome: str
    xg: FiniteFloat = Field(ge=0.0, le=1.0)
    assist_player_id: str | None = None
    xa: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)


class TeamAnalyticsSummary(BaseModel):
    """Full §15 team-level match analytics metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str
    score: int = Field(ge=0)
    possession_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    passes_attempted: int = Field(ge=0)
    passes_completed: int = Field(ge=0)
    progressive_passes: int = Field(ge=0)
    shots: int = Field(ge=0)
    shots_on_target: int = Field(ge=0)
    xg: FiniteFloat = Field(ge=0.0)
    xa: FiniteFloat = Field(ge=0.0)
    tackles: int = Field(ge=0)
    interceptions: int = Field(ge=0)
    dribbles: int = Field(ge=0)


class MatchAnalyticsReport(BaseModel):
    """Complete §15 analytics payload served by FastAPI and Screen 6/7 UI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str
    tick: int = Field(ge=0)
    xg_model: XGModelMetadata
    home_analytics: TeamAnalyticsSummary
    away_analytics: TeamAnalyticsSummary
    shot_map: tuple[ShotMapPoint, ...] = ()
    home_heatmap: HeatmapGrid
    away_heatmap: HeatmapGrid
    home_passing_network: TeamPassingNetwork
    away_passing_network: TeamPassingNetwork
    player_ratings: tuple[PlayerRatingBreakdown, ...] = ()
    decision_log_count: int = Field(ge=0)


def _is_progressive_pass(event: MatchEvent, attacks_positive_x: bool) -> bool:
    if event.start_position is None or event.end_position is None:
        return False
    dx = event.end_position.x - event.start_position.x
    forward = dx if attacks_positive_x else -dx
    return forward >= 10.0


def _find_opponent_gk_pos(world: WorldState, team_id: str):
    for player in world.players:
        if player.team_id != team_id and player.role == PlayerRole.GK:
            return player.position
    return None


def _compute_shots_and_xg(
    events: Sequence[MatchEvent],
    snapshots: Sequence[WorldState],
    pitch: Pitch,
    xg_model: LogisticXGModel,
) -> tuple[tuple[ShotMapPoint, ...], dict[str, float], dict[str, float], dict[str, float]]:
    snap_by_tick = {w.tick: w for w in snapshots}
    fallback_world = snapshots[-1] if snapshots else None
    last_pass_by_team: dict[str, MatchEvent] = {}
    shot_points: list[ShotMapPoint] = []
    xg_by_evt: dict[str, float] = {}
    xg_by_team: dict[str, float] = {}
    xa_by_team: dict[str, float] = {}

    for evt in events:
        if evt.event_type == MatchEventType.PASS and evt.team_id is not None and evt.outcome != EventOutcome.FAILED:
            last_pass_by_team[evt.team_id] = evt
            continue
        if evt.event_type != MatchEventType.SHOT or evt.team_id is None:
            continue
        world = snap_by_tick.get(evt.tick, fallback_world)
        if world is None:
            continue
        pos = evt.start_position or world.ball.position
        attacks_pos = world.team_attacks_positive_x(evt.team_id)
        under_pressure = any(
            distance_2d(p.position, pos) <= 2.5
            for p in world.players
            if p.team_id != evt.team_id
        )
        prev_pass = last_pass_by_team.get(evt.team_id)
        assist_id = None
        assist_type = "open_play"
        if prev_pass is not None and (evt.tick - prev_pass.tick) <= 60 and prev_pass.player_id != evt.player_id:
            assist_id = prev_pass.player_id
            assist_type = "pass"
        features = extract_shot_features(
            pos,
            attacks_pos,
            pitch,
            shot_type=str(evt.metadata.get("shot_type", "standard")),
            under_pressure=under_pressure,
            gk_pos=_find_opponent_gk_pos(world, evt.team_id),
            assist_type=assist_type,
        )
        xg_val = xg_model.predict(features).xg
        xg_by_evt[evt.event_id] = xg_val
        xg_by_team[evt.team_id] = xg_by_team.get(evt.team_id, 0.0) + xg_val
        xa_val = xg_val if assist_id is not None else 0.0
        if assist_id is not None:
            xa_by_team[evt.team_id] = xa_by_team.get(evt.team_id, 0.0) + xa_val
        shot_points.append(
            ShotMapPoint(
                event_id=evt.event_id,
                tick=evt.tick,
                team_id=evt.team_id,
                player_id=evt.player_id,
                x_m=round(pos.x, 2),
                y_m=round(pos.y, 2),
                outcome=evt.outcome.value,
                xg=round(xg_val, 4),
                assist_player_id=assist_id,
                xa=round(xa_val, 4),
            )
        )
    return tuple(shot_points), xg_by_evt, xg_by_team, xa_by_team


def _summarize_team(
    team_id: str,
    score: int,
    possession_pct: float,
    events: Sequence[MatchEvent],
    xg_by_team: Mapping[str, float],
    xa_by_team: Mapping[str, float],
    attacks_pos: bool,
) -> TeamAnalyticsSummary:
    passes_att = passes_cmp = prog_passes = shots = sot = tackles = inter = dribbles = 0
    for evt in events:
        if evt.team_id != team_id:
            continue
        if evt.event_type == MatchEventType.PASS:
            passes_att += 1
            if evt.outcome == EventOutcome.SUCCESS:
                passes_cmp += 1
                if _is_progressive_pass(evt, attacks_pos):
                    prog_passes += 1
        elif evt.event_type == MatchEventType.SHOT:
            shots += 1
            if evt.outcome in {EventOutcome.GOAL, EventOutcome.SAVED}:
                sot += 1
        elif evt.event_type == MatchEventType.TACKLE:
            tackles += 1
        elif evt.event_type == MatchEventType.INTERCEPTION:
            inter += 1
        elif evt.event_type == MatchEventType.DRIBBLE:
            dribbles += 1
    return TeamAnalyticsSummary(
        team_id=team_id,
        score=score,
        possession_pct=round(possession_pct, 1),
        passes_attempted=passes_att,
        passes_completed=passes_cmp,
        progressive_passes=prog_passes,
        shots=shots,
        shots_on_target=sot,
        xg=round(xg_by_team.get(team_id, 0.0), 3),
        xa=round(xa_by_team.get(team_id, 0.0), 3),
        tackles=tackles,
        interceptions=inter,
        dribbles=dribbles,
    )


def build_match_analytics_report(
    final_world: WorldState,
    events: Sequence[MatchEvent],
    snapshots: Sequence[WorldState] = (),
    *,
    pitch: Pitch | None = None,
    player_names: Mapping[str, str] | None = None,
    xg_model: LogisticXGModel | None = None,
    sample_confidence_by_player: Mapping[str, float] | None = None,
) -> MatchAnalyticsReport:
    """Assemble full §15 analytics report from authoritative engine outputs."""
    active_pitch = pitch or Pitch()
    active_xg = xg_model or load_or_fit_default_xg_model(pitch=active_pitch)
    used_snaps = tuple(snapshots) if snapshots else (final_world,)
    home_id, away_id = final_world.home_team_id, final_world.away_team_id

    h_poss = a_poss = 0
    for w in used_snaps:
        if w.ball.owner_id is not None:
            owner = w.get_player(w.ball.owner_id)
            if owner is not None:
                if owner.team_id == home_id:
                    h_poss += 1
                elif owner.team_id == away_id:
                    a_poss += 1
    total_poss = h_poss + a_poss
    h_pct = (100.0 * h_poss / total_poss) if total_poss > 0 else 50.0
    a_pct = 100.0 - h_pct

    shot_map, xg_by_evt, xg_by_team, xa_by_team = _compute_shots_and_xg(
        events, used_snaps, active_pitch, active_xg
    )
    return MatchAnalyticsReport(
        match_id=final_world.match_id,
        tick=final_world.tick,
        xg_model=active_xg.metadata,
        home_analytics=_summarize_team(
            home_id,
            final_world.home_score,
            h_pct,
            events,
            xg_by_team,
            xa_by_team,
            final_world.team_attacks_positive_x(home_id),
        ),
        away_analytics=_summarize_team(
            away_id,
            final_world.away_score,
            a_pct,
            events,
            xg_by_team,
            xa_by_team,
            final_world.team_attacks_positive_x(away_id),
        ),
        shot_map=shot_map,
        home_heatmap=compute_team_heatmap(used_snaps, home_id, active_pitch),
        away_heatmap=compute_team_heatmap(used_snaps, away_id, active_pitch),
        home_passing_network=build_passing_network(events, home_id, player_names),
        away_passing_network=build_passing_network(events, away_id, player_names),
        player_ratings=compute_player_ratings(
            final_world.players,
            events,
            player_names,
            shot_xg_by_event_id=xg_by_evt,
            sample_confidence_by_player=sample_confidence_by_player,
        ),
        decision_log_count=len(events),
    )


def build_match_analytics_from_replay(
    replay,
    *,
    xg_model: LogisticXGModel | None = None,
    player_names: Mapping[str, str] | None = None,
    sample_confidence_by_player: Mapping[str, float] | None = None,
) -> MatchAnalyticsReport:
    """Reconstruct full-match positions from replay so heatmaps/shots survive buffer rollover (Backlog item 1)."""
    from visualization.replay.playback import build_replay_trace

    pitch = Pitch(config=replay.metadata.config.pitch)
    frames = build_replay_trace(replay)
    full_snapshots = tuple(frame.world for frame in frames)
    return build_match_analytics_report(
        replay.final_world,
        replay.events,
        full_snapshots,
        pitch=pitch,
        player_names=player_names,
        xg_model=xg_model,
        sample_confidence_by_player=sample_confidence_by_player,
    )
