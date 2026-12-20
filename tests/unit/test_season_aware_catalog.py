"""Unit and integration tests for Step 27 season-aware identity registry and catalog lookups."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.main import create_app
from backend.services.catalog_service import CatalogService
from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.registry import (
    ClubMembershipRecord,
    PlayerIdentityRegistry,
    load_identity_registry,
    make_internal_player_id,
    make_internal_team_id,
    save_identity_registry,
)
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.player_state import PlayerRole


def _make_profile(
    *,
    player_id: str,
    player_name: str,
    team_id: str,
    team_name: str,
    competition: str,
    season: str,
    minutes: float,
    pace: float,
    provider: str = "statsbomb",
) -> PlayerProfile:
    prov = DataProvenance(
        provider=provider,
        source_url_or_id=f"test:{competition}:{season}",
        retrieval_date="2026-12-19",
        competition=competition,
        season=season,
        data_version="1.0",
        license_reference="test-fixture",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id=player_id,
        team_id=team_id,
        competition=competition,
        season=season,
        minutes_played=minutes,
        appearances=max(1, int(minutes // 90)),
        starts=max(1, int(minutes // 90)),
        goals=10,
    )
    feat = PlayerFeatureRow(
        player_id=player_id,
        team_id=team_id,
        competition=competition,
        season=season,
        minutes_played=minutes,
        appearances=raw.appearances,
    )
    quality = ProfileDataQuality(
        sample_confidence=min(1.0, minutes / 1800.0),
        minutes_played=minutes,
        smoothing_k_minutes=450.0,
        is_synthetic_test_fixture=True,
    )
    return PlayerProfile(
        player_id=player_id,
        player_name=player_name,
        team_id=team_id,
        team_name=team_name,
        season=season,
        competition=competition,
        position="ST",
        canonical_role=PlayerRole.ST,
        primary_position="Center Forward",
        minutes_played=minutes,
        raw_statistics=raw,
        feature_row=feat,
        attributes={"pace": pace, "shooting": 0.8},
        data_quality=quality,
        source_references=prov,
    )


def _write_cohort(data_dir: Path, slug: str, competition: str, season: str, profiles: list[PlayerProfile]) -> None:
    cohort = PlayerProfileCohort(
        competition=competition,
        season=season,
        config=ProfileGenerationConfig(),
        source_references=profiles[0].source_references,
        profiles=tuple(profiles),
    )
    save_player_profiles(cohort, data_dir / "profiles" / slug)


def test_registry_internal_ids_mappings_conflicts_and_persistence(tmp_path: Path) -> None:
    p1 = make_internal_player_id("statsbomb", "999")
    assert p1 == make_internal_player_id("StatsBomb", " 999 ")
    assert p1.startswith("ply_")
    assert make_internal_team_id("api_football", "157").startswith("clb_")

    reg = PlayerIdentityRegistry()
    internal = reg.register_mapping("statsbomb", "sb_10", internal_id="ply_star")
    assert internal == "ply_star"
    assert reg.register_mapping("api_football", "184", internal_id="ply_star") == "ply_star"
    assert reg.resolve_internal_id("api_football", "184") == "ply_star"
    assert reg.resolve_by_any_id("184", provider="api_football") == "ply_star"
    assert reg.resolve_by_any_id("184") == "ply_star"

    with pytest.raises(ValueError, match="conflict"):
        reg.register_mapping("api_football", "184", internal_id="ply_other")

    m_before = ClubMembershipRecord(
        internal_player_id="ply_star",
        internal_team_id="clb_a",
        team_name="Club A",
        competition="Bundesliga",
        season="2026/27",
        valid_from=date(2026, 8, 1),
        valid_to=date(2027, 1, 14),
    )
    m_after = ClubMembershipRecord(
        internal_player_id="ply_star",
        internal_team_id="clb_b",
        team_name="Club B",
        competition="Premier League",
        season="2026/27",
        valid_from=date(2027, 1, 15),
        valid_to=None,
        membership_type="loan",
    )
    reg.record_membership(m_before)
    reg.record_membership(m_before)  # Duplicate ignored.
    reg.record_membership(m_after)
    assert len(reg.get_memberships("ply_star")) == 2
    assert reg.active_club_on("ply_star", date(2026, 11, 1)).internal_team_id == "clb_a"  # type: ignore[union-attr]
    assert reg.active_club_on("ply_star", date(2027, 1, 15)).internal_team_id == "clb_b"  # type: ignore[union-attr]

    with pytest.raises(ValueError, match="valid_to"):
        ClubMembershipRecord(
            internal_player_id="ply_star",
            internal_team_id="clb_a",
            team_name="Club A",
            competition="Bundesliga",
            season="2026/27",
            valid_from=date(2027, 2, 1),
            valid_to=date(2027, 1, 1),
        )

    for fname in ("reg.json", "reg.json.gz"):
        saved = save_identity_registry(reg, tmp_path / fname)
        loaded = load_identity_registry(saved)
        assert loaded.resolve_internal_id("api_football", "184") == "ply_star"
        assert len(loaded.get_memberships("ply_star")) == 2


def test_preserve_existing_statsbomb_bundle_import() -> None:
    bundle_path = Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")
    if not bundle_path.exists():
        pytest.skip("StatsBomb processed bundle not present locally.")
    bundle = load_ingested_dataset(bundle_path)
    reg = PlayerIdentityRegistry()
    reg.register_from_bundle(bundle)
    first = bundle.identities[0]
    assert reg.resolve_internal_id(bundle.provenance.provider, first.player_id) == first.player_id
    assert len(reg.get_memberships(first.player_id, season=first.season)) == 1


def test_catalog_two_seasons_transfer_and_api_resolution(tmp_path: Path) -> None:
    reg = PlayerIdentityRegistry()
    reg.register_mapping("statsbomb", "sb_star", internal_id="ply_star")
    reg.register_mapping("api_football", "184", internal_id="ply_star")
    reg.register_mapping("statsbomb", "club_bay", internal_id="clb_bay", entity_type="club")
    reg.register_mapping("statsbomb", "club_lev", internal_id="clb_lev", entity_type="club")
    reg.record_membership(
        ClubMembershipRecord(
            internal_player_id="ply_star",
            internal_team_id="clb_bay",
            team_name="FC Bayern",
            competition="Bundesliga",
            season="2025/26",
            valid_from=date(2025, 8, 1),
            valid_to=date(2026, 6, 30),
        )
    )
    reg.record_membership(
        ClubMembershipRecord(
            internal_player_id="ply_star",
            internal_team_id="clb_bay",
            team_name="FC Bayern",
            competition="Bundesliga",
            season="2026/27",
            valid_from=date(2026, 8, 1),
            valid_to=date(2027, 1, 14),
        )
    )
    reg.record_membership(
        ClubMembershipRecord(
            internal_player_id="ply_star",
            internal_team_id="clb_lev",
            team_name="Bayer Leverkusen",
            competition="Bundesliga",
            season="2026/27",
            valid_from=date(2027, 1, 15),
            valid_to=None,
        )
    )
    save_identity_registry(reg, tmp_path / "profiles" / "identity_registry.json")

    _write_cohort(
        tmp_path,
        "bundesliga_2025_26",
        "Bundesliga",
        "2025/26",
        [
            _make_profile(
                player_id="sb_star",
                player_name="Alex Star",
                team_id="club_bay",
                team_name="FC Bayern",
                competition="Bundesliga",
                season="2025/26",
                minutes=1800.0,
                pace=0.72,
            )
        ],
    )
    _write_cohort(
        tmp_path,
        "bundesliga_2026_27",
        "Bundesliga",
        "2026/27",
        [
            _make_profile(
                player_id="sb_star",
                player_name="Alex Star",
                team_id="club_bay",
                team_name="FC Bayern",
                competition="Bundesliga",
                season="2026/27",
                minutes=900.0,
                pace=0.78,
            ),
            _make_profile(
                player_id="sb_star",
                player_name="Alex Star",
                team_id="club_lev",
                team_name="Bayer Leverkusen",
                competition="Bundesliga",
                season="2026/27",
                minutes=450.0,
                pace=0.84,
            ),
        ],
    )

    catalog = CatalogService(data_dir=tmp_path)
    p_2526 = catalog.get_profile("sb_star", team_id="club_bay", competition="Bundesliga", season="2025/26")
    p_2627_bay = catalog.get_profile("184", provider="api_football", on_date="2026-10-15")
    p_2627_lev = catalog.get_profile("184", provider="api_football", on_date="2027-02-01")
    assert p_2526 is not None and p_2526.attributes["pace"] == pytest.approx(0.72)
    assert p_2627_bay is not None and p_2627_bay.team_id == "club_bay" and p_2627_bay.attributes["pace"] == pytest.approx(0.78)
    assert p_2627_lev is not None and p_2627_lev.team_id == "club_lev" and p_2627_lev.attributes["pace"] == pytest.approx(0.84)

    with TestClient(create_app(data_dir=tmp_path)) as client:
        seasons_resp = client.get("/players/184/seasons", params={"provider": "api_football"})
        assert seasons_resp.status_code == 200
        assert len(seasons_resp.json()) == 3

        detail_resp = client.get(
            "/players/184",
            params={"provider": "api_football", "on_date": "2027-02-01"},
        )
        assert detail_resp.status_code == 200
        body = detail_resp.json()
        assert body["internal_player_id"] == "ply_star"
        assert body["summary"]["team_id"] == "club_lev"
        assert body["attributes"]["pace"] == pytest.approx(0.84)
        assert len(body["provider_mappings"]) >= 2
        assert len(body["memberships"]) == 3

    bay_25 = catalog.profiles_for_ids(["sb_star"], team_id="club_bay", competition="Bundesliga", season="2025/26")
    bay_26 = catalog.profiles_for_ids(["sb_star"], team_id="club_bay", competition="Bundesliga", season="2026/27")
    lev_26 = catalog.profiles_for_ids(["sb_star"], team_id="club_lev", competition="Bundesliga", season="2026/27")
    assert bay_25["sb_star"].attributes["pace"] == pytest.approx(0.72)
    assert bay_26["sb_star"].attributes["pace"] == pytest.approx(0.78)
    assert lev_26["sb_star"].attributes["pace"] == pytest.approx(0.84)


def test_catalog_concurrent_reads_and_reloads() -> None:
    catalog = CatalogService(data_dir="data")
    teams = catalog.list_teams()
    assert len(teams) >= 2
    sample_players = catalog.list_team_players(teams[0].team_id)
    assert sample_players
    pid = sample_players[0].player_id
    comp = sample_players[0].competition
    season = sample_players[0].season
    tid = sample_players[0].team_id

    def _reader(_: int) -> int:
        hits = 0
        for _ in range(100):
            if catalog.get_player_summary(pid, team_id=tid, competition=comp, season=season) is not None:
                hits += 1
        return hits

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_reader, idx) for idx in range(8)]
        catalog.reload()
        results = [f.result() for f in futures]
    assert all(count == 100 for count in results)
