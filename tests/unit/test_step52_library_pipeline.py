"""Tests for Step 52: library adapters, feature coverage matrix, and real mixed-club workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.api.schemas.api_models import (
    MatchCreateRequest,
    PlayerSlotSelection,
    TeamLineupSelection,
)
from backend.services.catalog_service import CatalogService
from backend.services.match_manager import MatchSessionManager
from player_model.ingestion.library_adapters import (
    DEFAULT_FEATURE_COVERAGE_MATRIX,
    OptionalLibraryUnavailableError,
    build_bundle_coverage_report,
    derive_event_features_from_bundle,
    load_kloppy_dataset,
    load_soccerdata_reader,
    load_statsbombpy_matches,
    probe_installed_libraries,
)
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.storage import load_player_profiles
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match


def test_step52_library_probe_and_optional_import_errors() -> None:
    statuses = probe_installed_libraries()
    by_pkg = {s.package: s for s in statuses}
    assert set(by_pkg) == {"soccerdata", "statsbombpy", "socceraction", "kloppy", "databallpy"}
    assert len(DEFAULT_FEATURE_COVERAGE_MATRIX) >= 8
    kinds = {row.measurement_kind for row in DEFAULT_FEATURE_COVERAGE_MATRIX}
    assert {"direct", "derived_event", "game_rating", "unavailable"} <= kinds

    if not by_pkg["soccerdata"].installed:
        with pytest.raises(OptionalLibraryUnavailableError):
            load_soccerdata_reader("Understat")
    if not by_pkg["statsbombpy"].installed:
        with pytest.raises(OptionalLibraryUnavailableError):
            load_statsbombpy_matches(9, 281)
    if not by_pkg["kloppy"].installed:
        with pytest.raises(OptionalLibraryUnavailableError):
            load_kloppy_dataset("metrica")


def test_step52_derive_event_features_splits_per90_and_missing_values() -> None:
    prov = DataProvenance(
        provider="statsbomb_open_data",
        source_url_or_id="unit:52",
        retrieval_date="2026-12-20",
        competition="Test",
        season="2026/27",
        data_version="1.0",
        license_reference="test",
        is_synthetic_test_fixture=True,
    )
    bundle = IngestedDatasetBundle(
        provenance=prov,
        matches=(
            IngestedMatchRecord(
                match_id="m1",
                competition="Test",
                season="2026/27",
                home_team_id="h",
                home_team_name="H",
                away_team_id="a",
                away_team_name="A",
                home_starting_xi=("p1",),
                away_starting_xi=("p0",),
                duration_seconds=5400.0,
                event_count=5,
            ),
        ),
        identities=(
            PlayerIdentityRecord(player_id="p1", player_name="A", team_id="h", team_name="H", competition="Test", season="2026/27", primary_position="CM", canonical_role=PlayerRole.CM),
            PlayerIdentityRecord(player_id="p0", player_name="Zero Min", team_id="a", team_name="A", competition="Test", season="2026/27", primary_position="ST", canonical_role=PlayerRole.ST),
        ),
        season_stats=(
            RawSeasonStatsRecord(player_id="p1", team_id="h", competition="Test", season="2026/27", minutes_played=90.0, appearances=1, starts=1),
            RawSeasonStatsRecord(player_id="p0", team_id="a", competition="Test", season="2026/27", minutes_played=0.0, appearances=1, starts=0),
        ),
        events=(
            IngestedEventRecord(event_id="e1", match_id="m1", period=1, timestamp_seconds=1.0, player_id="p1", team_id="h", event_type="Pass", start_x_m=60.0, start_y_m=34.0, end_x_m=90.0, end_y_m=34.0, outcome="Complete", under_pressure=True),
            IngestedEventRecord(event_id="e2", match_id="m1", period=1, timestamp_seconds=2.0, player_id="p1", team_id="h", event_type="Pass", start_x_m=50.0, start_y_m=34.0, end_x_m=45.0, end_y_m=34.0, outcome="Incomplete", under_pressure=True),
            IngestedEventRecord(event_id="e3", match_id="m1", period=1, timestamp_seconds=3.0, player_id="p1", team_id="h", event_type="Carry", start_x_m=40.0, start_y_m=20.0, end_x_m=52.0, end_y_m=20.0),
            IngestedEventRecord(event_id="e4", match_id="m1", period=1, timestamp_seconds=4.0, player_id="p1", team_id="h", event_type="Dribble", start_x_m=52.0, start_y_m=20.0),
            IngestedEventRecord(event_id="e5", match_id="m1", period=1, timestamp_seconds=5.0, player_id="p1", team_id="h", event_type="Shot", start_x_m=95.0, start_y_m=34.0, xg=0.25),
        ),
    )
    feats = derive_event_features_from_bundle(bundle)
    p1 = feats["p1"]
    assert p1.passes_total == 2 and p1.passes_completed == 1
    assert p1.forward_passes == 1 and p1.backward_passes == 1
    assert p1.long_passes == 1 and p1.progressive_passes == 1
    assert p1.final_third_passes == 1 and p1.box_entries_pass == 1
    assert p1.under_pressure_pass_completion == pytest.approx(0.5)
    assert p1.carries == 1 and p1.take_ons == 1  # Kept separate!
    assert p1.progressive_carry_distance_m == pytest.approx(12.0)
    assert p1.xg_total == pytest.approx(0.25) and p1.xg_per_shot == pytest.approx(0.25)
    assert p1.passes_per_90 == pytest.approx(2.0)
    assert p1.post_shot_xg is None and p1.sprint_speed_mps is None

    # Zero-minute player never gets fabricated per-90 rates.
    assert feats["p0"].passes_per_90 is None


def test_step52_real_statsbomb_coverage_and_multiclub_mixed_xi_workflow() -> None:
    bundle_path = Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")
    prof_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    if not bundle_path.is_file() or not prof_path.is_file():
        pytest.skip("Local StatsBomb 9_281 dataset not present")

    bundle = load_ingested_dataset(bundle_path)
    cohort = load_player_profiles(prof_path)
    cov = build_bundle_coverage_report(bundle, cohort.profiles)
    assert cov.player_count == 51 and cov.match_count == 2 and cov.event_count == 7553
    assert cov.field_coverage_pct["passes_attempted"] == 100.0
    assert cov.field_coverage_pct["xa"] == 0.0
    assert "post_shot_xg" in cov.unavailable_metrics

    # Real mixed-club XI using 3 clubs, a GK, a limited-minutes player (17.27m), and missing fields (xa/aerial_duels).
    cat = CatalogService("data")
    search = cat.search_players("", include_baseline=False, limit=400)
    sb_results = [item for item in search.results if item.season == "2023/2024"]
    by_id = {item.player_id: item for item in sb_results}
    gk_home = by_id["8667"]  # Lukáš Hrádecký (Bayer Leverkusen)
    gk_away = by_id["12420"]  # Frederik Rønnow (Union Berlin)
    limited = by_id["13329"]  # Silas Katompa Mvumpa (VfB Stuttgart, 17.27 min)
    assert limited.minutes_played < 30.0

    # Lazy cached profile load preserves unavailable fields cleanly.
    prof_loaded_1 = cat.load_player_profile_on_demand(limited.player_id, competition=limited.competition, season=limited.season)
    prof_loaded_2 = cat.load_player_profile_on_demand(limited.player_id, competition=limited.competition, season=limited.season)
    assert prof_loaded_1 is not None and prof_loaded_2 is not None
    assert prof_loaded_2.from_cache is True

    outfield = [p for p in sb_results if p.canonical_role != PlayerRole.GK and p.player_id != limited.player_id]
    assert len(outfield) >= 20
    home_picks = [gk_home, limited, *outfield[:9]]
    away_picks = [gk_away, *outfield[9:19]]
    assert len({p.team_name for p in home_picks}) >= 2  # Mixed clubs!

    mgr = MatchSessionManager(cat)
    req = MatchCreateRequest(
        seed=52,
        max_ticks=40,
        nominal_half_seconds=30.0,
        home_name="Bundesliga Mix A",
        away_name="Bundesliga Mix B",
        allow_mixed_clubs=True,
        home=TeamLineupSelection(
            team_id="mix_a",
            team_name="Bundesliga Mix A",
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(home_picks)
            ),
            manual_mode=True,
        ),
        away=TeamLineupSelection(
            team_id="mix_b",
            team_name="Bundesliga Mix B",
            slots=tuple(
                PlayerSlotSelection(slot_index=i, player_id=p.player_id, source_team_id=p.team_id, competition=p.competition, season=p.season)
                for i, p in enumerate(away_picks)
            ),
            manual_mode=True,
        ),
    )
    st = mgr.create_match(req)
    mgr.step_match(st.match_id, 20)
    replay = mgr.get_replay(st.match_id)
    assert len(replay.metadata.player_profile_versions) == 22
    ver = replay_recorded_match(replay)
    assert ver.matched is True, ver.divergence_reason
