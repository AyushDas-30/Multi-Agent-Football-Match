"""Per-90 feature extraction, ratio metrics, and match-level split helpers (§7.5, §7.7)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
import math

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import (
    IngestedDatasetBundle,
    IngestedEventRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from simulation.coordinates import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS


class PlayerFeatureRow(BaseModel):
    """Per-90 and ratio features for one player-season cohort member."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str
    team_id: str
    competition: str
    season: str
    minutes_played: float = Field(ge=0.0)
    appearances: int = Field(ge=0)
    # Optional features stay None when upstream data is missing or denominator is absent.
    passes_per90: float | None = None
    progressive_passes_per90: float | None = None
    key_passes_per90: float | None = None
    crosses_per90: float | None = None
    shots_per90: float | None = None
    xg_per90: float | None = None
    goals_per90: float | None = None
    assists_per90: float | None = None
    dribbles_attempted_per90: float | None = None
    dribbles_completed_per90: float | None = None
    tackles_per90: float | None = None
    interceptions_per90: float | None = None
    pressures_per90: float | None = None
    defensive_actions_per90: float | None = None
    fouls_per90: float | None = None
    pass_completion_rate: float | None = None
    dribble_success_rate: float | None = None
    shot_accuracy: float | None = None
    xg_per_shot: float | None = None
    forward_pass_rate: float | None = None
    pressure_pass_rate: float | None = None
    crossing_share: float | None = None
    shooting_tendency_raw: float | None = None
    safe_pass_rate: float | None = None
    xa_per90: float | None = None
    missing_fields: tuple[str, ...] = ()


def _per90(value: float | int | None, minutes: float) -> float | None:
    if value is None or minutes <= 0.0:
        return None
    return float(value) * 90.0 / minutes


def _safe_ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _compute_event_contextual_rates(
    events: Sequence[IngestedEventRecord],
) -> tuple[float | None, float | None, float | None]:
    passes = [ev for ev in events if ev.event_type == "Pass"]
    if not passes:
        return None, None, None
    directional_passes = [
        ev for ev in passes if ev.start_x_m is not None and ev.end_x_m is not None
    ]
    forward_rate = (
        sum(1 for ev in directional_passes if ev.end_x_m > ev.start_x_m)
        / len(directional_passes)
        if directional_passes
        else None
    )
    under_pressure_rate = sum(1 for ev in passes if ev.under_pressure) / len(passes)
    safe_rate = (
        sum(
            1
            for ev in passes
            if ev.outcome == "complete" and not ev.under_pressure
        )
        / len(passes)
    )
    return forward_rate, under_pressure_rate, safe_rate


def compute_player_feature_row(
    identity: PlayerIdentityRecord,
    stats: RawSeasonStatsRecord,
    player_events: Sequence[IngestedEventRecord] = (),
) -> PlayerFeatureRow:
    """Compute §7.5 per-90 and behavioural ratio features while tracking missing fields."""
    mins = stats.minutes_played
    forward_rate, under_pressure_rate, safe_rate = _compute_event_contextual_rates(player_events)
    attack_actions = None
    if stats.shots is not None and stats.passes_attempted is not None:
        attack_actions = stats.shots + stats.passes_attempted + (stats.dribbles_attempted or 0)

    row_values: dict[str, float | None] = {
        "passes_per90": _per90(stats.passes_attempted, mins),
        "progressive_passes_per90": _per90(stats.progressive_passes, mins),
        "key_passes_per90": _per90(stats.key_passes, mins),
        "crosses_per90": _per90(stats.crosses, mins),
        "shots_per90": _per90(stats.shots, mins),
        "xg_per90": _per90(stats.xg, mins),
        "goals_per90": _per90(stats.goals, mins),
        "assists_per90": _per90(stats.assists, mins),
        "dribbles_attempted_per90": _per90(stats.dribbles_attempted, mins),
        "dribbles_completed_per90": _per90(stats.dribbles_completed, mins),
        "tackles_per90": _per90(stats.tackles, mins),
        "interceptions_per90": _per90(stats.interceptions, mins),
        "pressures_per90": _per90(stats.pressures, mins),
        "defensive_actions_per90": _per90(stats.defensive_actions, mins),
        "fouls_per90": _per90(stats.fouls_committed, mins),
        "pass_completion_rate": _safe_ratio(stats.passes_completed, stats.passes_attempted),
        "dribble_success_rate": _safe_ratio(stats.dribbles_completed, stats.dribbles_attempted),
        "shot_accuracy": _safe_ratio(stats.shots_on_target, stats.shots),
        "xg_per_shot": _safe_ratio(stats.xg, stats.shots),
        "forward_pass_rate": forward_rate,
        "pressure_pass_rate": under_pressure_rate,
        "crossing_share": _safe_ratio(stats.crosses, stats.passes_attempted),
        "shooting_tendency_raw": _safe_ratio(stats.shots, attack_actions),
        "safe_pass_rate": safe_rate,
        "xa_per90": _per90(stats.xa, mins),
    }
    missing = tuple(sorted(name for name, val in row_values.items() if val is None))
    return PlayerFeatureRow(
        player_id=identity.player_id,
        team_id=identity.team_id,
        competition=identity.competition,
        season=identity.season,
        minutes_played=mins,
        appearances=stats.appearances,
        missing_fields=missing,
        **row_values,
    )


def _is_progressive(ev: IngestedEventRecord) -> bool:
    if None in (ev.start_x_m, ev.start_y_m, ev.end_x_m, ev.end_y_m):
        return False
    goal_x, goal_y = PITCH_LENGTH_METERS, PITCH_WIDTH_METERS / 2.0
    d_start = math.hypot(goal_x - float(ev.start_x_m), goal_y - float(ev.start_y_m))
    d_end = math.hypot(goal_x - float(ev.end_x_m), goal_y - float(ev.end_y_m))
    return (d_start - d_end) >= 10.0


def _build_split_stat_record(
    key: tuple[str, str],
    evs: list[IngestedEventRecord],
    appearances: int,
    starts: int,
    est_minutes: float,
    base: RawSeasonStatsRecord | None,
    bundle: IngestedDatasetBundle,
    full_match_count: bool,
) -> RawSeasonStatsRecord:
    passes = [e for e in evs if e.event_type == "Pass"]
    completed_passes = [e for e in passes if e.outcome == "complete"]
    shots = [e for e in evs if e.event_type == "Shot"]
    dribbles = [e for e in evs if e.event_type == "Dribble"]
    return RawSeasonStatsRecord(
        player_id=key[0],
        team_id=key[1],
        competition=base.competition if base else bundle.provenance.competition,
        season=base.season if base else bundle.provenance.season,
        minutes_played=est_minutes,
        appearances=appearances,
        starts=starts,
        goals=sum(1 for s in shots if s.shot_outcome == "Goal"),
        assists=base.assists if full_match_count and base else None,
        shots=len(shots),
        shots_on_target=sum(
            1 for s in shots if s.shot_outcome in {"Goal", "Saved", "Saved to Post"}
        ),
        xg=sum(float(s.xg or 0.0) for s in shots),
        xa=None,
        passes_attempted=len(passes),
        passes_completed=len(completed_passes),
        progressive_passes=sum(1 for p in completed_passes if _is_progressive(p)),
        key_passes=base.key_passes if full_match_count and base else None,
        crosses=base.crosses if full_match_count and base else None,
        dribbles_attempted=len(dribbles),
        dribbles_completed=sum(1 for d in dribbles if d.outcome == "Complete"),
        tackles=sum(1 for e in evs if e.event_type == "Duel"),
        interceptions=sum(1 for e in evs if e.event_type == "Interception"),
        pressures=sum(1 for e in evs if e.event_type == "Pressure"),
        aerial_duels=None,
        defensive_actions=sum(
            1
            for e in evs
            if e.event_type in {"Duel", "Interception", "Clearance", "Block", "Ball Recovery"}
        ),
        fouls_committed=sum(1 for e in evs if e.event_type == "Foul Committed"),
        yellow_cards=None,
        red_cards=None,
    )


def _reaggregate_stats_for_matches(
    bundle: IngestedDatasetBundle,
    included_match_ids: set[str],
) -> tuple[RawSeasonStatsRecord, ...]:
    """Recompute player season stats strictly from events in included_match_ids (§7.7)."""
    included_matches = [m for m in bundle.matches if m.match_id in included_match_ids]
    events_by_player: dict[tuple[str, str], list[IngestedEventRecord]] = defaultdict(list)
    active_matches_by_player: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ev in bundle.events:
        if ev.match_id in included_match_ids and ev.player_id is not None:
            events_by_player[(ev.player_id, ev.team_id)].append(ev)
            active_matches_by_player[(ev.player_id, ev.team_id)].add(ev.match_id)

    starts_by_player: dict[tuple[str, str], int] = defaultdict(int)
    minutes_by_player: dict[tuple[str, str], float] = defaultdict(float)
    for match in included_matches:
        match_min = match.duration_seconds / 60.0
        for team_id, xi in (
            (match.home_team_id, match.home_starting_xi),
            (match.away_team_id, match.away_starting_xi),
        ):
            for pid in xi:
                starts_by_player[(pid, team_id)] += 1
                minutes_by_player[(pid, team_id)] += match_min
                active_matches_by_player[(pid, team_id)].add(match.match_id)

    orig_stats = {(s.player_id, s.team_id): s for s in bundle.season_stats}
    full_match_count = len(included_matches) == len(bundle.matches)
    return tuple(
        _build_split_stat_record(
            key=key,
            evs=events_by_player[key],
            appearances=len(active_matches_by_player[key]),
            starts=starts_by_player[key],
            est_minutes=minutes_by_player[key] or 45.0 * len(active_matches_by_player[key]),
            base=orig_stats.get(key),
            bundle=bundle,
            full_match_count=full_match_count,
        )
        for key in sorted(active_matches_by_player.keys())
    )


def split_bundle_by_matches(
    bundle: IngestedDatasetBundle,
    held_out_match_ids: Iterable[str],
) -> tuple[IngestedDatasetBundle, IngestedDatasetBundle]:
    """Split an ingested bundle cleanly into disjoint train and held-out sets (§7.7)."""
    held_out_set = set(held_out_match_ids)
    train_matches = tuple(m for m in bundle.matches if m.match_id not in held_out_set)
    test_matches = tuple(m for m in bundle.matches if m.match_id in held_out_set)
    if not train_matches or not test_matches:
        raise ValueError("Match split requires at least one match in both train and held-out sets.")

    train_ids = {m.match_id for m in train_matches}
    test_ids = {m.match_id for m in test_matches}
    train_stats = _reaggregate_stats_for_matches(bundle, train_ids)
    test_stats = _reaggregate_stats_for_matches(bundle, test_ids)
    train_keys = {(s.player_id, s.team_id) for s in train_stats}
    test_keys = {(s.player_id, s.team_id) for s in test_stats}

    train_bundle = IngestedDatasetBundle(
        provenance=bundle.provenance,
        matches=train_matches,
        identities=tuple(i for i in bundle.identities if (i.player_id, i.team_id) in train_keys),
        season_stats=train_stats,
        events=tuple(e for e in bundle.events if e.match_id in train_ids),
    )
    test_bundle = IngestedDatasetBundle(
        provenance=bundle.provenance,
        matches=test_matches,
        identities=tuple(i for i in bundle.identities if (i.player_id, i.team_id) in test_keys),
        season_stats=test_stats,
        events=tuple(e for e in bundle.events if e.match_id in test_ids),
    )
    return train_bundle, test_bundle
