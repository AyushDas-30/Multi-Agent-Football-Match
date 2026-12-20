"""Step 65: Collect real 2026/27 top-5 European players and verify mixed-club XIs & offline replay."""

from __future__ import annotations

import json
from pathlib import Path

from backend.api.schemas.api_models import (
    MatchCreateRequest,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from player_model.ingestion.espn_top5 import collect_espn_top5_cohort
from player_model.profiles.storage import load_player_profiles
from simulation.config import PHYSICS_VERSION_V2
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match


def main() -> int:
    sb_prof_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    sb_profiles = load_player_profiles(sb_prof_path).profiles if sb_prof_path.is_file() else ()

    summary = collect_espn_top5_cohort(
        teams_per_league=2,
        existing_statsbomb_profiles=sb_profiles,
    )

    # Demonstrate two manually assembled mixed-club XIs across ALL 5 leagues using CatalogService cache.
    cat = CatalogService("data")
    espn_hits = [
        h for h in cat.search_players("", include_baseline=False, offline=True, limit=400).results
        if h.player_id.startswith("espn_")
    ]
    gks = [h for h in espn_hits if h.canonical_role == PlayerRole.GK]
    limited = [h for h in espn_hits if h.canonical_role != PlayerRole.GK and 0 < h.minutes_played <= 180]
    others = [h for h in espn_hits if h.canonical_role != PlayerRole.GK and h not in limited]
    assert len(gks) >= 2 and len(limited) >= 1 and len(others) >= 19

    # Spread picks across leagues so both XIs are genuinely multi-league mixed-club teams.
    home_picks = [gks[0], limited[0], *others[0:9]]
    away_picks = [gks[1], *others[9:19]]
    home_leagues = sorted({p.competition for p in home_picks})
    away_leagues = sorted({p.competition for p in away_picks})

    mgr = MatchSessionManager(cat)
    req = MatchCreateRequest(
        seed=65,
        physics_config_version=PHYSICS_VERSION_V2,
        max_ticks=60,
        nominal_half_seconds=30.0,
        home_name="Top-5 Mix Alpha",
        away_name="Top-5 Mix Beta",
        allow_mixed_clubs=True,
        home=TeamLineupSelection(
            team_id="top5_a",
            team_name="Top-5 Mix Alpha",
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(home_picks)
            ),
            manual_mode=True,
        ),
        away=TeamLineupSelection(
            team_id="top5_b",
            team_name="Top-5 Mix Beta",
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(away_picks)
            ),
            manual_mode=True,
        ),
    )
    st = mgr.create_match(req)
    mgr.step_match(st.match_id, 40)
    replay = mgr.get_replay(st.match_id)
    ver = replay_recorded_match(replay)
    assert ver.matched is True, ver.divergence_reason

    result = {
        "collection": summary,
        "mixed_xi_demo": {
            "home_leagues": home_leagues,
            "away_leagues": away_leagues,
            "home_clubs_count": len({p.team_name for p in home_picks}),
            "away_clubs_count": len({p.team_name for p in away_picks}),
            "home_gk": gks[0].player_name,
            "away_gk": gks[1].player_name,
            "limited_minutes_player": {
                "name": limited[0].player_name,
                "minutes_est": limited[0].minutes_played,
                "club": limited[0].team_name,
                "league": limited[0].competition,
            },
            "profile_versions_recorded": len(replay.metadata.player_profile_versions),
            "replay_matched": ver.matched,
            "physics_config_version": replay.metadata.physics_config_version,
        },
    }
    out = Path("experiments/results/step65_top5_collection.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
