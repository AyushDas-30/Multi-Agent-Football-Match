"""Public ESPN 2026/27 top-5 European league player collector with explicit missingness (Step 65)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import unicodedata

import requests

from player_model.features.per90 import compute_player_feature_row
from player_model.ingestion.registry import PlayerIdentityRegistry, save_identity_registry
from player_model.ingestion.schemas import (
    DataProvenance,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.player_state import PlayerRole

ESPN_TOP5_LEAGUES: tuple[tuple[str, str], ...] = (
    ("eng.1", "Premier League"),
    ("ger.1", "1. Bundesliga"),
    ("esp.1", "La Liga"),
    ("ita.1", "Serie A"),
    ("fra.1", "Ligue 1"),
)

ESPN_MISSING_FIELDS: tuple[str, ...] = (
    "exact_minutes_played",
    "xg",
    "xa",
    "passes_attempted",
    "passes_completed",
    "progressive_passes",
    "key_passes",
    "crosses",
    "dribbles_attempted",
    "dribbles_completed",
    "tackles",
    "interceptions",
    "pressures",
    "aerial_duels",
    "defensive_actions",
    "post_shot_xg",
    "sprint_speed_mps",
)

_ESPN_POS_TO_ROLE: dict[str, PlayerRole] = {
    "G": PlayerRole.GK,
    "GK": PlayerRole.GK,
    "D": PlayerRole.CB,
    "CD": PlayerRole.CB,
    "CB": PlayerRole.CB,
    "LB": PlayerRole.LB,
    "RB": PlayerRole.RB,
    "M": PlayerRole.CM,
    "CM": PlayerRole.CM,
    "DM": PlayerRole.CDM,
    "AM": PlayerRole.CAM,
    "LM": PlayerRole.LM,
    "RM": PlayerRole.RM,
    "F": PlayerRole.ST,
    "ST": PlayerRole.ST,
    "CF": PlayerRole.ST,
    "LW": PlayerRole.LW,
    "RW": PlayerRole.RW,
}


def _fold_name(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def _extract_stat_map(athlete: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    stats_root = athlete.get("statistics") or {}
    for cat in (stats_root.get("splits") or {}).get("categories") or []:
        for st in cat.get("stats") or []:
            name = st.get("name")
            val = st.get("value")
            if isinstance(name, str) and isinstance(val, (int, float)):
                out[name] = float(val)
    return out


def _estimate_minutes(appearances: int, sub_ins: int) -> float:
    starts = max(0, appearances - sub_ins)
    # Explicit documented proxy when upstream lacks exact minutes (90/start, 25/sub).
    return float(starts * 90 + sub_ins * 25)


def _clamp01(v: float) -> float:
    return max(0.05, min(0.95, round(v, 4)))


def _athlete_to_profile(
    athlete: dict,
    *,
    team_id: str,
    team_name: str,
    competition: str,
    season: str,
    provenance: DataProvenance,
) -> PlayerProfile:
    aid = str(athlete["id"])
    full_name = str(athlete.get("fullName") or athlete.get("displayName") or aid)
    abbr = str((athlete.get("position") or {}).get("abbreviation") or "M").upper()
    role = _ESPN_POS_TO_ROLE.get(abbr, PlayerRole.CM)
    smap = _extract_stat_map(athlete)

    apps = int(smap.get("appearances", 0.0))
    sub_ins = int(smap.get("subIns", 0.0))
    starts = max(0, apps - sub_ins)
    est_minutes = _estimate_minutes(apps, sub_ins)

    goals = int(smap["totalGoals"]) if "totalGoals" in smap else None
    assists = int(smap["goalAssists"]) if "goalAssists" in smap else None
    shots = int(smap["totalShots"]) if "totalShots" in smap else None
    sot = int(smap["shotsOnTarget"]) if "shotsOnTarget" in smap else None
    fouls = int(smap["foulsCommitted"]) if "foulsCommitted" in smap else None
    yellows = int(smap["yellowCards"]) if "yellowCards" in smap else None
    reds = int(smap["redCards"]) if "redCards" in smap else None

    raw = RawSeasonStatsRecord(
        player_id=f"espn_{aid}",
        team_id=f"espn_{team_id}",
        competition=competition,
        season=season,
        minutes_played=est_minutes,
        appearances=apps,
        starts=starts,
        goals=goals,
        assists=assists,
        shots=shots,
        shots_on_target=sot,
        fouls_committed=fouls,
        yellow_cards=yellows,
        red_cards=reds,
    )
    # Separate direct ESPN measurements from role priors so estimates remain distinguishable.
    conf = round(est_minutes / (est_minutes + 450.0), 4) if est_minutes > 0 else 0.0
    measured_finishing: float | None = None
    if est_minutes > 0 and goals is not None and shots is not None and shots > 0:
        shot_conv = min(1.0, (goals / shots) * 2.5)
        measured_finishing = _clamp01(0.5 + conf * (shot_conv - 0.5))
    gk_saves = smap.get("saves", 0.0)
    gk_faced = smap.get("shotsFaced", 0.0)
    measured_gk: float | None = (
        _clamp01(0.55 + conf * ((gk_saves / gk_faced) - 0.70))
        if role == PlayerRole.GK and gk_faced > 0
        else None
    )
    role_defaults = {
        "passing": 0.66 if role in {PlayerRole.CM, PlayerRole.CDM, PlayerRole.CAM} else 0.56,
        "dribbling": 0.68 if role in {PlayerRole.LW, PlayerRole.RW, PlayerRole.CAM} else 0.55,
        "finishing": 0.72 if role in {PlayerRole.ST, PlayerRole.LW, PlayerRole.RW} else 0.50,
        "tackling": 0.70 if role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB, PlayerRole.CDM} else 0.42,
        "pace": 0.62 if role != PlayerRole.GK else 0.48,
        "stamina_rating": 0.68 if est_minutes >= 450 else 0.58,
    }
    technical: dict[str, float | None] = {"finishing": measured_finishing}
    physical: dict[str, float | None] = {"pace": None, "stamina_proxy": None}
    goalkeeping: dict[str, float | None] = {"shot_stopping": measured_gk} if role == PlayerRole.GK else {}
    attributes = {
        k: float(v)
        for k, v in (
            ("finishing", measured_finishing),
            ("goalkeeping", measured_gk),
        )
        if v is not None
    }
    ident = PlayerIdentityRecord(
        player_id=f"espn_{aid}",
        player_name=full_name,
        team_id=f"espn_{team_id}",
        team_name=team_name,
        competition=competition,
        season=season,
        primary_position=abbr,
        canonical_role=role,
    )
    feat = compute_player_feature_row(ident, raw)
    prof = PlayerProfile(
        player_id=f"espn_{aid}",
        player_name=full_name,
        team_id=f"espn_{team_id}",
        team_name=team_name,
        season=season,
        competition=competition,
        position=abbr,
        canonical_role=role,
        primary_position=abbr,
        minutes_played=est_minutes,
        raw_statistics=raw,
        feature_row=feat,
        technical=technical,
        physical=physical,
        goalkeeping=goalkeeping,
        attributes=attributes,
        role_policy_defaults=role_defaults,
        data_quality=ProfileDataQuality(
            sample_confidence=conf,
            minutes_played=est_minutes,
            smoothing_k_minutes=450.0,
            missing_fields=ESPN_MISSING_FIELDS,
            is_synthetic_test_fixture=False,
        ),
        source_references=provenance,
    )
    return build_profile_with_evidence(prof)


def collect_espn_top5_cohort(
    *,
    teams_per_league: int = 2,
    season_label: str = "2026/2027",
    cache_dir: str | Path = "data/snapshots/espn_top5_2026_27",
    profiles_out_dir: str | Path = "data/profiles/espn_top5_2026_27",
    registry_path: str | Path = "data/profiles/identity_registry.json",
    existing_statsbomb_profiles: tuple[PlayerProfile, ...] = (),
) -> dict[str, object]:
    """Fetch real 2026/27 players across all 5 top European leagues and save cached cohort."""
    session = requests.Session()
    session.headers.update({"User-Agent": "football-agents-research/0.1"})
    now_iso = datetime.now(timezone.utc).isoformat()
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    profiles: list[PlayerProfile] = []
    league_counts: dict[str, int] = {}
    club_names: list[str] = []

    for code, league_name in ESPN_TOP5_LEAGUES:
        teams_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/teams"
        t_resp = session.get(teams_url, timeout=15)
        t_resp.raise_for_status()
        teams_payload = t_resp.json()
        entries = teams_payload["sports"][0]["leagues"][0]["teams"][:teams_per_league]
        league_counts[league_name] = 0

        for entry in entries:
            team = entry["team"]
            tid = str(team["id"])
            tname = str(team["displayName"])
            club_names.append(tname)
            ros_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/teams/{tid}/roster?enable=stats"
            r_resp = session.get(ros_url, timeout=15)
            r_resp.raise_for_status()
            ros_payload = r_resp.json()
            raw_cache_file = cache_root / f"{code}_{tid}.json"
            raw_cache_file.write_text(json.dumps(ros_payload, indent=2), encoding="utf-8")

            prov = DataProvenance(
                provider="espn_public_json",
                source_url_or_id=ros_url,
                retrieval_date=now_iso,
                competition=league_name,
                season=season_label,
                data_version=hashlib.sha256(r_resp.content).hexdigest()[:12],
                license_reference="ESPN public web JSON (research/personal use; cache locally and throttle)",
                known_coverage_limitations=ESPN_MISSING_FIELDS,
                is_synthetic_test_fixture=False,
            )
            for ath in ros_payload.get("athletes") or []:
                profiles.append(
                    _athlete_to_profile(
                        ath,
                        team_id=tid,
                        team_name=tname,
                        competition=league_name,
                        season=season_label,
                        provenance=prov,
                    )
                )
                league_counts[league_name] += 1
            time.sleep(0.25)

    root_prov = DataProvenance(
        provider="espn_public_json",
        source_url_or_id="https://site.api.espn.com/apis/site/v2/sports/soccer/{top5}/teams/*/roster?enable=stats",
        retrieval_date=now_iso,
        competition="Top 5 European Leagues",
        season=season_label,
        data_version=f"espn_top5_{len(profiles)}",
        license_reference="ESPN public web JSON (research/personal use; cache locally and throttle)",
        known_coverage_limitations=ESPN_MISSING_FIELDS,
        is_synthetic_test_fixture=False,
    )
    cohort = PlayerProfileCohort(
        competition="Top 5 European Leagues",
        season=season_label,
        config=ProfileGenerationConfig(),
        source_references=root_prov,
        profiles=tuple(profiles),
    )
    save_player_profiles(cohort, Path(profiles_out_dir))

    # Populate identity registry with ESPN IDs and link exact unambiguous StatsBomb matches.
    reg = PlayerIdentityRegistry()
    sb_by_name: dict[str, list[PlayerProfile]] = {}
    for sp in existing_statsbomb_profiles:
        sb_by_name.setdefault(_fold_name(sp.player_name), []).append(sp)
        reg.register_mapping("statsbomb_open_data", sp.player_id, internal_id=f"ply_sb_{sp.player_id}")
    linked = 0
    for ep in profiles:
        raw_eid = ep.player_id.removeprefix("espn_")
        sb_hits = sb_by_name.get(_fold_name(ep.player_name), [])
        if len(sb_hits) == 1:
            internal_id = f"ply_sb_{sb_hits[0].player_id}"
            linked += 1
        else:
            internal_id = f"ply_espn_{raw_eid}"
        reg.register_mapping("espn_public_json", raw_eid, internal_id=internal_id)
    save_identity_registry(reg, Path(registry_path))

    return {
        "season": season_label,
        "clubs_collected": club_names,
        "league_counts": league_counts,
        "total_profiles": len(profiles),
        "linked_to_statsbomb_identities": linked,
        "profiles_dir": str(profiles_out_dir),
        "cache_dir": str(cache_dir),
        "registry_path": str(registry_path),
    }
