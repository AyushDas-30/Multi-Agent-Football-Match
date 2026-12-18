"""StatsBomb Open Data legal historical ingestion adapter (§6.1–6.3)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import urllib.request

from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from simulation.coordinates import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS
from simulation.player_state import PlayerRole

STATSBOMB_OPEN_DATA_BASE_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
)
STATSBOMB_LICENSE_REF = (
    "StatsBomb Open Data Public License (non-commercial research and educational use; "
    "StatsBomb attribution required per https://github.com/statsbomb/open-data)"
)
STATSBOMB_KNOWN_LIMITATIONS: tuple[str, ...] = (
    "Event-stream dataset; continuous 22-player optical tracking is absent outside 360 freeze-frames.",
    "Player expected assists (xa) and physical height_cm are unavailable in base exports.",
)
TRANSFORMATION_VERSION = "1.0.0"

STATS_BOMB_POSITION_TO_ROLE: dict[str, PlayerRole] = {
    "Goalkeeper": PlayerRole.GK,
    "Right Back": PlayerRole.RB,
    "Right Wing Back": PlayerRole.RB,
    "Right Center Back": PlayerRole.CB,
    "Center Back": PlayerRole.CB,
    "Left Center Back": PlayerRole.CB,
    "Left Back": PlayerRole.LB,
    "Left Wing Back": PlayerRole.LB,
    "Center Defensive Midfield": PlayerRole.CDM,
    "Right Defensive Midfield": PlayerRole.CDM,
    "Left Defensive Midfield": PlayerRole.CDM,
    "Right Midfield": PlayerRole.CM,
    "Right Center Midfield": PlayerRole.CM,
    "Center Midfield": PlayerRole.CM,
    "Left Center Midfield": PlayerRole.CM,
    "Left Midfield": PlayerRole.CM,
    "Center Attacking Midfield": PlayerRole.CAM,
    "Right Attacking Midfield": PlayerRole.CAM,
    "Left Attacking Midfield": PlayerRole.CAM,
    "Right Wing": PlayerRole.RW,
    "Left Wing": PlayerRole.LW,
    "Right Center Forward": PlayerRole.ST,
    "Center Forward": PlayerRole.ST,
    "Left Center Forward": PlayerRole.ST,
    "Secondary Striker": PlayerRole.ST,
}


def statsbomb_coords_to_pitch_m(
    location: Sequence[float] | None,
) -> tuple[float | None, float | None]:
    """Convert StatsBomb (120x80 yd top-left) coordinates to canonical (105x68 m bottom-left)."""
    if not location or len(location) < 2:
        return None, None
    raw_x, raw_y = float(location[0]), float(location[1])
    x_m = max(0.0, min(PITCH_LENGTH_METERS, raw_x * (PITCH_LENGTH_METERS / 120.0)))
    y_m = max(0.0, min(PITCH_WIDTH_METERS, (80.0 - raw_y) * (PITCH_WIDTH_METERS / 80.0)))
    return x_m, y_m


def _map_position_role(position_name: str) -> PlayerRole:
    role = STATS_BOMB_POSITION_TO_ROLE.get(position_name)
    if role is not None:
        return role
    lowered = position_name.lower()
    if "goalkeeper" in lowered:
        return PlayerRole.GK
    if "back" in lowered:
        return PlayerRole.CB
    if "wing" in lowered:
        return PlayerRole.RW if "right" in lowered else PlayerRole.LW
    if "forward" in lowered or "striker" in lowered:
        return PlayerRole.ST
    return PlayerRole.CM


def _parse_mmss_minutes(clock_str: str | None) -> float:
    if not clock_str:
        return 0.0
    parts = clock_str.split(":")
    if len(parts) != 2:
        return 0.0
    return float(parts[0]) + float(parts[1]) / 60.0


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _fetch_immutable_file(url: str, destination: Path) -> str:
    """Download URL once without mutating existing immutable raw files (§6.3)."""
    if destination.exists():
        return _sha256_bytes(destination.read_bytes())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=20) as response:
        payload = response.read()
    destination.write_bytes(payload)
    return _sha256_bytes(payload)


def fetch_statsbomb_open_data(
    competition_id: int,
    season_id: int,
    raw_dir: str | Path,
    *,
    max_matches: int | None = 2,
    base_url: str = STATSBOMB_OPEN_DATA_BASE_URL,
) -> Path:
    """Fetch immutable StatsBomb Open Data JSONs into data/raw with checksum manifest."""
    root = Path(raw_dir)
    hashes: dict[str, str] = {}
    comp_path = root / "competitions.json"
    hashes["competitions.json"] = _fetch_immutable_file(f"{base_url}/competitions.json", comp_path)

    matches_rel = f"matches/{competition_id}/{season_id}.json"
    matches_path = root / matches_rel
    hashes[matches_rel] = _fetch_immutable_file(f"{base_url}/{matches_rel}", matches_path)
    matches = json.loads(matches_path.read_text(encoding="utf-8"))
    selected = matches[:max_matches] if max_matches is not None else matches

    for match in selected:
        match_id = match["match_id"]
        for folder in ("lineups", "events"):
            rel = f"{folder}/{match_id}.json"
            hashes[rel] = _fetch_immutable_file(f"{base_url}/{rel}", root / rel)

    manifest = {
        "provider": "statsbomb_open_data",
        "base_url": base_url,
        "competition_id": competition_id,
        "season_id": season_id,
        "retrieval_date": datetime.now(timezone.utc).isoformat(),
        "license_reference": STATSBOMB_LICENSE_REF,
        "match_ids": [m["match_id"] for m in selected],
        "sha256": hashes,
    }
    manifest_path = root / f"manifest_{competition_id}_{season_id}.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _extract_period_end_minutes(events: list[dict[str, Any]]) -> dict[int, float]:
    end_minutes: dict[int, float] = {1: 45.0, 2: 90.0}
    for event in events:
        if event.get("type", {}).get("name") == "Half End":
            period = int(event["period"])
            minute = float(event["minute"]) + float(event.get("second", 0.0)) / 60.0
            end_minutes[period] = max(end_minutes.get(period, 45.0 * period), minute)
    return end_minutes


def _player_minutes_in_match(
    positions: list[dict[str, Any]],
    period_ends: dict[int, float],
) -> float:
    total = 0.0
    for stint in positions:
        start_m = _parse_mmss_minutes(stint.get("from"))
        to_str = stint.get("to")
        end_period = stint.get("to_period") or stint.get("from_period") or 2
        end_m = _parse_mmss_minutes(to_str) if to_str else period_ends.get(int(end_period), 90.0)
        total += max(0.0, end_m - start_m)
    return total


def _init_stat_bucket() -> dict[str, Any]:
    return {
        "minutes": 0.0,
        "appearances": 0,
        "starts": 0,
        "goals": 0,
        "assists": 0,
        "shots": 0,
        "shots_on_target": 0,
        "xg": 0.0,
        "passes_attempted": 0,
        "passes_completed": 0,
        "progressive_passes": 0,
        "key_passes": 0,
        "crosses": 0,
        "dribbles_attempted": 0,
        "dribbles_completed": 0,
        "tackles": 0,
        "interceptions": 0,
        "pressures": 0,
        "defensive_actions": 0,
        "fouls_committed": 0,
        "yellow_cards": 0,
        "red_cards": 0,
    }


def _is_progressive_pass(
    start_x: float | None, start_y: float | None, end_x: float | None, end_y: float | None
) -> bool:
    if start_x is None or start_y is None or end_x is None or end_y is None:
        return False
    goal_x, goal_y = PITCH_LENGTH_METERS, PITCH_WIDTH_METERS / 2.0
    start_dist = math.hypot(goal_x - start_x, goal_y - start_y)
    end_dist = math.hypot(goal_x - end_x, goal_y - end_y)
    return (start_dist - end_dist) >= 10.0


def _accumulate_pass(
    event: dict[str, Any],
    bucket: dict[str, Any],
    start_xy: tuple[float | None, float | None],
    end_xy: tuple[float | None, float | None],
) -> tuple[str | None, str | None]:
    p = event.get("pass", {})
    pass_type = p.get("height", {}).get("name")
    bucket["passes_attempted"] += 1
    completed = "outcome" not in p
    outcome = "complete" if completed else p["outcome"].get("name")
    if completed:
        bucket["passes_completed"] += 1
        if _is_progressive_pass(*start_xy, *end_xy):
            bucket["progressive_passes"] += 1
    if p.get("cross"):
        bucket["crosses"] += 1
    if p.get("shot_assist") or p.get("goal_assist"):
        bucket["key_passes"] += 1
    if p.get("goal_assist"):
        bucket["assists"] += 1
    return outcome, pass_type


def _accumulate_shot(
    event: dict[str, Any], bucket: dict[str, Any]
) -> tuple[str | None, str | None, float]:
    s = event.get("shot", {})
    shot_outcome = s.get("outcome", {}).get("name")
    xg_val = float(s.get("statsbomb_xg", 0.0))
    bucket["shots"] += 1
    bucket["xg"] += xg_val
    if shot_outcome in {"Goal", "Saved", "Saved to Post"}:
        bucket["shots_on_target"] += 1
    if shot_outcome == "Goal":
        bucket["goals"] += 1
    return shot_outcome, shot_outcome, xg_val


def _accumulate_event_stats(
    event: dict[str, Any],
    bucket: dict[str, Any],
    start_xy: tuple[float | None, float | None],
    end_xy: tuple[float | None, float | None],
) -> tuple[str | None, str | None, str | None, float | None]:
    etype = event.get("type", {}).get("name", "")
    if etype == "Pass":
        outcome, pass_type = _accumulate_pass(event, bucket, start_xy, end_xy)
        return outcome, pass_type, None, None
    if etype == "Shot":
        outcome, shot_outcome, xg_val = _accumulate_shot(event, bucket)
        return outcome, None, shot_outcome, xg_val
    if etype == "Dribble":
        outcome = event.get("dribble", {}).get("outcome", {}).get("name")
        bucket["dribbles_attempted"] += 1
        if outcome == "Complete":
            bucket["dribbles_completed"] += 1
        return outcome, None, None, None
    if etype == "Pressure":
        bucket["pressures"] += 1
    elif etype == "Interception":
        bucket["interceptions"] += 1
        bucket["defensive_actions"] += 1
        return event.get("interception", {}).get("outcome", {}).get("name"), None, None, None
    elif etype == "Duel" and event.get("duel", {}).get("type", {}).get("name") == "Tackle":
        bucket["tackles"] += 1
        bucket["defensive_actions"] += 1
        return event.get("duel", {}).get("outcome", {}).get("name"), None, None, None
    elif etype in {"Clearance", "Block", "Ball Recovery"}:
        bucket["defensive_actions"] += 1
    elif etype == "Foul Committed":
        bucket["fouls_committed"] += 1
    return None, None, None, None


def _upsert_identity(
    identities: dict[tuple[str, str], PlayerIdentityRecord],
    player: dict[str, Any],
    team_id: str,
    team_name: str,
    competition: str,
    season: str,
    positions: list[dict[str, Any]],
) -> None:
    pid = str(player["player_id"])
    key = (pid, team_id)
    primary = (
        identities[key].primary_position
        if key in identities
        else str(positions[0]["position"])
    )
    prev_secondary = identities[key].secondary_positions if key in identities else ()
    seen_positions = tuple(
        pos
        for pos in dict.fromkeys(
            list(prev_secondary) + [str(s["position"]) for s in positions]
        )
        if pos != primary
    )
    identities[key] = PlayerIdentityRecord(
        player_id=pid,
        player_name=str(player["player_name"]),
        team_id=team_id,
        team_name=team_name,
        competition=competition,
        season=season,
        primary_position=primary,
        secondary_positions=seen_positions,
        canonical_role=_map_position_role(primary),
        jersey_number=player.get("jersey_number"),
    )


def _update_player_lineup_stats(
    bucket: dict[str, Any],
    player: dict[str, Any],
    positions: list[dict[str, Any]],
    period_ends: dict[int, float],
    started: bool,
) -> None:
    bucket["minutes"] += _player_minutes_in_match(positions, period_ends)
    bucket["appearances"] += 1
    if started:
        bucket["starts"] += 1
    for card in player.get("cards", []):
        ctype = card.get("card_type", "")
        if "Yellow" in ctype:
            bucket["yellow_cards"] += 1
        if "Red" in ctype:
            bucket["red_cards"] += 1


def _to_season_stat_record(
    key: tuple[str, str],
    bucket: dict[str, Any],
    competition: str,
    season: str,
) -> RawSeasonStatsRecord:
    pid, tid = key
    return RawSeasonStatsRecord(
        player_id=pid,
        team_id=tid,
        competition=competition,
        season=season,
        minutes_played=bucket["minutes"],
        appearances=bucket["appearances"],
        starts=bucket["starts"],
        goals=bucket["goals"],
        assists=bucket["assists"],
        shots=bucket["shots"],
        shots_on_target=bucket["shots_on_target"],
        xg=bucket["xg"],
        xa=None,
        passes_attempted=bucket["passes_attempted"],
        passes_completed=bucket["passes_completed"],
        progressive_passes=bucket["progressive_passes"],
        key_passes=bucket["key_passes"],
        crosses=bucket["crosses"],
        dribbles_attempted=bucket["dribbles_attempted"],
        dribbles_completed=bucket["dribbles_completed"],
        tackles=bucket["tackles"],
        interceptions=bucket["interceptions"],
        pressures=bucket["pressures"],
        aerial_duels=None,
        defensive_actions=bucket["defensive_actions"],
        fouls_committed=bucket["fouls_committed"],
        yellow_cards=bucket["yellow_cards"],
        red_cards=bucket["red_cards"],
    )


def _build_event_record(
    ev: dict[str, Any],
    match_id: str,
    pid: str | None,
    tid: str,
    start_xy: tuple[float | None, float | None],
    end_xy: tuple[float | None, float | None],
    outcome_tuple: tuple[str | None, str | None, str | None, float | None],
) -> IngestedEventRecord:
    outcome, pass_type, shot_outcome, xg_val = outcome_tuple
    body_part = (
        ev.get("pass", {}).get("body_part", {}).get("name")
        or ev.get("shot", {}).get("body_part", {}).get("name")
    )
    return IngestedEventRecord(
        event_id=str(ev["id"]),
        match_id=match_id,
        period=int(ev["period"]),
        timestamp_seconds=float(ev["minute"]) * 60.0 + float(ev.get("second", 0.0)),
        player_id=pid,
        team_id=tid,
        event_type=str(ev["type"]["name"]),
        start_x_m=start_xy[0],
        start_y_m=start_xy[1],
        end_x_m=end_xy[0],
        end_y_m=end_xy[1],
        outcome=outcome,
        under_pressure=bool(ev.get("under_pressure", False)),
        body_part=body_part,
        pass_type=pass_type,
        shot_outcome=shot_outcome,
        xg=xg_val,
        related_event_ids=tuple(str(r) for r in ev.get("related_events", ())),
    )


class StatsBombOpenDataProvider:
    """StatsBomb Open Data ingestion adapter honoring §6.1–6.3."""

    def __init__(self, raw_dir: str | Path) -> None:
        self.raw_dir = Path(raw_dir)

    @property
    def provider_name(self) -> str:
        return "statsbomb_open_data"

    def _read_json(self, rel_path: str) -> Any:
        path = self.raw_dir / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing immutable raw StatsBomb file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _build_provenance(
        self, competition_id: int, season_id: int, competition_name: str, season_name: str
    ) -> DataProvenance:
        manifest_path = self.raw_dir / f"manifest_{competition_id}_{season_id}.json"
        retrieval = (
            json.loads(manifest_path.read_text(encoding="utf-8")).get("retrieval_date", "")
            if manifest_path.exists()
            else datetime.now(timezone.utc).date().isoformat()
        )
        return DataProvenance(
            provider=self.provider_name,
            source_url_or_id=f"{STATSBOMB_OPEN_DATA_BASE_URL}/matches/{competition_id}/{season_id}.json",
            retrieval_date=retrieval or datetime.now(timezone.utc).date().isoformat(),
            competition=competition_name,
            season=season_name,
            data_version=f"statsbomb_{competition_id}_{season_id}",
            license_reference=STATSBOMB_LICENSE_REF,
            transformation_version=TRANSFORMATION_VERSION,
            known_coverage_limitations=STATSBOMB_KNOWN_LIMITATIONS,
            is_synthetic_test_fixture=False,
        )

    def _ingest_lineups_for_match(
        self,
        raw_lineups: list[dict[str, Any]],
        period_ends: dict[int, float],
        competition: str,
        season: str,
        identities: dict[tuple[str, str], PlayerIdentityRecord],
        stats: dict[tuple[str, str], dict[str, Any]],
    ) -> dict[str, tuple[str, ...]]:
        starting_by_team: dict[str, tuple[str, ...]] = {}
        for team_entry in raw_lineups:
            team_id = str(team_entry["team_id"])
            team_name = str(team_entry["team_name"])
            starters: list[str] = []
            for player in team_entry.get("lineup", []):
                positions = player.get("positions", [])
                if not positions:
                    continue
                pid = str(player["player_id"])
                started = any(s.get("start_reason") == "Starting XI" for s in positions)
                if started:
                    starters.append(pid)
                _upsert_identity(
                    identities, player, team_id, team_name, competition, season, positions
                )
                _update_player_lineup_stats(
                    stats[(pid, team_id)], player, positions, period_ends, started
                )
            starting_by_team[team_id] = tuple(starters)
        return starting_by_team

    def _ingest_match_events(
        self,
        match_id: str,
        raw_events: list[dict[str, Any]],
        identities: dict[tuple[str, str], PlayerIdentityRecord],
        stats: dict[tuple[str, str], dict[str, Any]],
        event_records: list[IngestedEventRecord],
    ) -> int:
        parsed_count = 0
        for ev in raw_events:
            team_obj = ev.get("team")
            if team_obj is None:
                continue
            tid = str(team_obj["id"])
            player_obj = ev.get("player")
            pid = str(player_obj["id"]) if player_obj is not None else None
            start_xy = statsbomb_coords_to_pitch_m(ev.get("location"))
            raw_end = (
                ev.get("pass", {}).get("end_location")
                or ev.get("shot", {}).get("end_location")
                or ev.get("carry", {}).get("end_location")
            )
            end_xy = statsbomb_coords_to_pitch_m(raw_end)
            outcome_tuple = (
                _accumulate_event_stats(ev, stats[(pid, tid)], start_xy, end_xy)
                if pid is not None and (pid, tid) in identities
                else (None, None, None, None)
            )
            if start_xy[0] is not None or ev.get("type", {}).get("name") in {"Pass", "Shot", "Dribble"}:
                parsed_count += 1
                event_records.append(
                    _build_event_record(ev, match_id, pid, tid, start_xy, end_xy, outcome_tuple)
                )
        return parsed_count

    def _ingest_single_match(
        self,
        match: dict[str, Any],
        competition_name: str,
        season_name: str,
        identities: dict[tuple[str, str], PlayerIdentityRecord],
        stats: dict[tuple[str, str], dict[str, Any]],
        event_records: list[IngestedEventRecord],
    ) -> IngestedMatchRecord:
        mid = str(match["match_id"])
        raw_lineups = self._read_json(f"lineups/{mid}.json")
        raw_events = self._read_json(f"events/{mid}.json")
        period_ends = _extract_period_end_minutes(raw_events)
        starters = self._ingest_lineups_for_match(
            raw_lineups, period_ends, competition_name, season_name, identities, stats
        )
        parsed_count = self._ingest_match_events(mid, raw_events, identities, stats, event_records)
        home_id = str(match["home_team"]["home_team_id"])
        away_id = str(match["away_team"]["away_team_id"])
        duration_min = period_ends.get(max(period_ends), 90.0)
        return IngestedMatchRecord(
            match_id=mid,
            competition=competition_name,
            season=season_name,
            home_team_id=home_id,
            home_team_name=str(match["home_team"]["home_team_name"]),
            away_team_id=away_id,
            away_team_name=str(match["away_team"]["away_team_name"]),
            home_starting_xi=starters.get(home_id, ()),
            away_starting_xi=starters.get(away_id, ()),
            duration_seconds=max(60.0, duration_min * 60.0),
            event_count=parsed_count,
        )

    def load_dataset(
        self,
        competition_id: str | int,
        season_id: str | int,
        *,
        max_matches: int | None = None,
    ) -> IngestedDatasetBundle:
        """Transform immutable local StatsBomb JSONs into an IngestedDatasetBundle."""
        comp_id, seas_id = int(competition_id), int(season_id)
        matches_raw = self._read_json(f"matches/{comp_id}/{seas_id}.json")
        selected = matches_raw[:max_matches] if max_matches is not None else matches_raw
        if not selected:
            raise ValueError(f"No matches found for competition={comp_id}, season={seas_id}.")

        competition_name = str(selected[0]["competition"]["competition_name"])
        season_name = str(selected[0]["season"]["season_name"])
        provenance = self._build_provenance(comp_id, seas_id, competition_name, season_name)

        identities: dict[tuple[str, str], PlayerIdentityRecord] = {}
        stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(_init_stat_bucket)
        event_records: list[IngestedEventRecord] = []
        match_records = tuple(
            self._ingest_single_match(
                match, competition_name, season_name, identities, stats, event_records
            )
            for match in selected
        )
        season_records = tuple(
            _to_season_stat_record(key, stats[key], competition_name, season_name)
            for key in sorted(stats.keys())
        )
        ordered_identities = tuple(identities[key] for key in sorted(identities.keys()))
        return IngestedDatasetBundle(
            provenance=provenance,
            matches=match_records,
            identities=ordered_identities,
            season_stats=season_records,
            events=tuple(event_records),
        )
