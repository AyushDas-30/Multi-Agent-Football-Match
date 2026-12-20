"""Tests for updated Phase 2: Steps 31-35 and Backlog items 2 & 4."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api.schemas.api_models import GlobalPlayerSearchItem
from backend.main import create_app
from backend.services.catalog_service import CatalogService
from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.registry import PlayerIdentityRegistry, save_identity_registry
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.sync import DataSnapshotSyncManager
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import save_replay
from simulation.replay.schemas import MatchReplay


def _profile(
    pid: str,
    name: str,
    team_id: str,
    team_name: str,
    comp: str,
    season: str,
    role: PlayerRole,
    *,
    minutes: float = 900.0,
    passing: float = 0.75,
    missing_fields: tuple[str, ...] = (),
) -> PlayerProfile:
    prov = DataProvenance(
        provider="statsbomb",
        source_url_or_id=f"test:{comp}:{season}",
        retrieval_date="2026-12-19",
        competition=comp,
        season=season,
        data_version="1.0",
        license_reference="test-fixture",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id=pid,
        team_id=team_id,
        competition=comp,
        season=season,
        minutes_played=minutes,
        appearances=max(1, int(minutes // 90)),
        starts=max(1, int(minutes // 90)),
        passes_attempted=250,
        passes_completed=200,
    )
    feat = PlayerFeatureRow(
        player_id=pid,
        team_id=team_id,
        competition=comp,
        season=season,
        minutes_played=minutes,
        appearances=raw.appearances,
        missing_fields=missing_fields,
    )
    prof = PlayerProfile(
        player_id=pid,
        player_name=name,
        team_id=team_id,
        team_name=team_name,
        season=season,
        competition=comp,
        position=role.value.upper(),
        canonical_role=role,
        primary_position=role.value.upper(),
        minutes_played=minutes,
        raw_statistics=raw,
        feature_row=feat,
        technical={"passing": passing},
        physical={"stamina_proxy": 0.7},
        attributes={"passing": passing},
        data_quality=ProfileDataQuality(
            sample_confidence=min(1.0, minutes / (minutes + 450.0)),
            minutes_played=minutes,
            smoothing_k_minutes=450.0,
            missing_fields=missing_fields,
            is_synthetic_test_fixture=True,
        ),
        source_references=prov,
    )
    return build_profile_with_evidence(prof)


def _seed_multiclub_catalog(root: Path) -> None:
    profiles: list[PlayerProfile] = [
        _profile("m_bay", "Thomas Müller", "bay", "FC Bayern", "Bundesliga", "2026/27", PlayerRole.CAM, passing=0.88),
        _profile("m_wol", "Thomas Müller", "wol", "VfL Wolfsburg", "Bundesliga", "2026/27", PlayerRole.ST, passing=0.61),
        _profile("gk_bay", "Manuel Neuer", "bay", "FC Bayern", "Bundesliga", "2026/27", PlayerRole.GK, passing=0.82),
        _profile("gk_lev", "Lukas Hrádecký", "lev", "Bayer Leverkusen", "Bundesliga", "2026/27", PlayerRole.GK, passing=0.74),
        _profile("sub_hot", "Florian Wirtz", "lev", "Bayer Leverkusen", "Bundesliga", "2026/27", PlayerRole.CAM, passing=0.95),
    ]
    for i in range(1, 23):
        tid, tname = ("bay", "FC Bayern") if i <= 11 else ("ars", "Arsenal FC")
        comp = "Bundesliga" if i <= 11 else "Premier League"
        profiles.append(
            _profile(
                f"out_{i:02d}",
                f"Player {i:02d}",
                tid,
                tname,
                comp,
                "2026/27",
                PlayerRole.CM,
                passing=0.55 + (i % 5) * 0.05,
                missing_fields=("xg",),
            )
        )

    cohort = PlayerProfileCohort(
        competition="Mixed",
        season="2026/27",
        config=ProfileGenerationConfig(),
        source_references=profiles[0].source_references,
        profiles=tuple(profiles),
    )
    save_player_profiles(cohort, root / "profiles" / "mixed_2026_27")

    reg = PlayerIdentityRegistry()
    reg.register_mapping("statsbomb", "m_bay", internal_id="ply_muller_bay")
    reg.register_mapping("api_football", "1001", internal_id="ply_muller_bay")
    save_identity_registry(reg, root / "profiles" / "identity_registry.json")


def test_step31_global_search_accents_and_namesakes(tmp_path: Path) -> None:
    _seed_multiclub_catalog(tmp_path)
    catalog = CatalogService(data_dir=tmp_path)

    # Accent-insensitive partial search returns both namesakes from distinct clubs.
    res = catalog.search_players("muller")
    assert res.total_matches == 2
    clubs = {item.team_name for item in res.results}
    ids = {item.player_id for item in res.results}
    assert clubs == {"FC Bayern", "VfL Wolfsburg"}
    assert ids == {"m_bay", "m_wol"}

    # Accent-insensitive search for Hrádecký without accents.
    gk_res = catalog.search_players("hradecky", position="GK")
    assert len(gk_res.results) == 1
    assert gk_res.results[0].player_id == "gk_lev"

    # Offline search flags limited coverage explicitly.
    off = catalog.search_players("muller", offline=True)
    assert off.offline_mode is True
    assert off.limited_coverage is True
    assert off.coverage_note and "offline" in off.coverage_note.lower()


def test_step32_lazy_profile_cache_and_unavailable_fields(tmp_path: Path) -> None:
    _seed_multiclub_catalog(tmp_path)
    catalog = CatalogService(data_dir=tmp_path)

    provider_calls = {"search": 0, "detail": 0}

    def _remote_search(query: str):
        provider_calls["search"] += 1
        return [
            GlobalPlayerSearchItem(
                player_id="rem_99",
                internal_player_id="ply_rem_99",
                player_name="Kylian Mbappé",
                team_id="rma",
                team_name="Real Madrid",
                competition="La Liga",
                season="2026/27",
                position="ST",
                canonical_role=PlayerRole.ST,
                minutes_played=1200.0,
                sample_confidence=0.73,
                source_provider="mock_provider",
            )
        ]

    def _remote_detail(pid: str):
        provider_calls["detail"] += 1
        if pid != "rem_99":
            return None
        return _profile("rem_99", "Kylian Mbappé", "rma", "Real Madrid", "La Liga", "2026/27", PlayerRole.ST, passing=0.91, missing_fields=("sprint_speed",))

    found = catalog.search_players("mbappe", provider_search=_remote_search)
    assert provider_calls["search"] == 1
    assert provider_calls["detail"] == 0  # Search does NOT fetch detailed stats eagerly.
    assert any(h.player_id == "rem_99" for h in found.results)

    first = catalog.load_player_profile_on_demand("rem_99", profile_fetcher=_remote_detail)
    second = catalog.load_player_profile_on_demand("rem_99", profile_fetcher=_remote_detail)
    assert first is not None and first.from_cache is False
    assert "sprint_speed" in first.unavailable_fields
    assert second is not None and second.from_cache is True
    assert provider_calls["detail"] == 1  # Repeated selection reuses cache!


def test_step33_34_35_mixed_club_validation_manual_sub_replay_and_baseline(tmp_path: Path) -> None:
    _seed_multiclub_catalog(tmp_path)
    app = create_app(data_dir=tmp_path)

    home_slots = [
        {"slot_index": 0, "player_id": "gk_bay", "source_team_id": "bay", "competition": "Bundesliga", "season": "2026/27"},
        *[
            {
                "slot_index": idx,
                "player_id": f"out_{idx:02d}",
                "source_team_id": "bay" if idx <= 11 else "ars",
                "competition": "Bundesliga" if idx <= 11 else "Premier League",
                "season": "2026/27",
            }
            for idx in range(1, 11)
        ],
    ]
    away_slots = [
        {"slot_index": 0, "player_id": "gk_lev", "source_team_id": "lev", "competition": "Bundesliga", "season": "2026/27"},
        *[
            {
                "slot_index": idx,
                "player_id": f"out_{idx + 10:02d}",
                "source_team_id": "bay" if idx + 10 <= 11 else "ars",
                "competition": "Bundesliga" if idx + 10 <= 11 else "Premier League",
                "season": "2026/27",
            }
            for idx in range(1, 11)
        ],
    ]

    with TestClient(app) as client:
        # Step 34: Reject unknown ID showing affected slot & reject alias duplicate across sides.
        bad_unknown = list(home_slots)
        bad_unknown[3] = {"slot_index": 3, "player_id": "does_not_exist"}
        r_unk = client.post(
            "/matches/preview",
            json={
                "home_name": "Alpha Select",
                "away_name": "Beta Select",
                "allow_mixed_clubs": True,
                "home": {"team_id": "custom_h", "slots": bad_unknown, "manual_mode": True},
                "away": {"team_id": "custom_a", "slots": away_slots, "manual_mode": True},
            },
        )
        assert r_unk.json()["valid"] is False
        assert any("Home slot 3" in e for e in r_unk.json()["errors"])

        bad_alias_h = list(home_slots)
        bad_alias_h[5] = {"slot_index": 5, "player_id": "m_bay"}
        bad_alias_a = list(away_slots)
        bad_alias_a[5] = {"slot_index": 5, "player_id": "1001", "provider": "api_football"}
        r_dup = client.post(
            "/matches/preview",
            json={
                "home_name": "Alpha Select",
                "away_name": "Beta Select",
                "allow_mixed_clubs": True,
                "home": {"team_id": "custom_h", "slots": bad_alias_h, "manual_mode": True},
                "away": {"team_id": "custom_a", "slots": bad_alias_a, "manual_mode": True},
            },
        )
        assert r_dup.json()["valid"] is False
        assert any("both teams" in e for e in r_dup.json()["errors"])

        # Step 34: Mixed-club XI with NO bench accepted cleanly.
        r_nobench = client.post(
            "/matches/preview",
            json={
                "home_name": "Alpha Select",
                "away_name": "Beta Select",
                "allow_mixed_clubs": True,
                "home": {"team_id": "custom_h", "slots": home_slots, "manual_mode": True},
                "away": {"team_id": "custom_a", "slots": away_slots, "manual_mode": True},
            },
        )
        assert r_nobench.json()["valid"] is True
        assert r_nobench.json()["home_team_name"] == "Alpha Select"
        assert r_nobench.json()["away_team_name"] == "Beta Select"

        # Step 35 + Backlog items 2 & 4: Launch with 1 optional substitute, apply manual sub, verify replay!
        created = client.post(
            "/matches",
            json={
                "seed": 35,
                "physics_config_version": "1.0.0",
                "max_ticks": 60,
                "nominal_half_seconds": 30.0,
                "home_name": "Dream Home XI",
                "away_name": "Dream Away XI",
                "allow_mixed_clubs": True,
                "home": {
                    "team_id": "custom_h",
                    "formation": "4-3-3",
                    "slots": home_slots,
                    "substitutes": [
                        {"player_id": "sub_hot", "source_team_id": "lev", "competition": "Bundesliga", "season": "2026/27"}
                    ],
                    "manual_mode": True,
                },
                "away": {
                    "team_id": "custom_a",
                    "formation": "4-4-2",
                    "slots": away_slots,
                    "manual_mode": True,
                },
            },
        )
        assert created.status_code == 200
        match_id = created.json()["match_id"]
        session = app.state.matches._require(match_id)

        # Backlog item 4: bench agent uses team policy & substitute's OWN profile.
        sub_agent = session.engine._agents["sub_hot"]  # type: ignore[attr-defined]
        assert sub_agent.profile is not None and sub_agent.profile.attributes["passing"] == pytest.approx(0.95)
        assert client.post(f"/matches/{match_id}/step", json={"ticks": 10}).status_code == 200
        before_inst = dict(session.engine.active_instructions)  # type: ignore[attr-defined]
        sub_resp = client.post(
            f"/matches/{match_id}/substitutions",
            json={
                "team_id": "custom_h",
                "player_out_id": "out_05",
                "player_in_id": "sub_hot",
                "reason": "late_tactical_change",
            },
        )
        assert sub_resp.status_code == 200 and sub_resp.json()["accepted"] is True
        assert any(p["player_id"] == "sub_hot" for p in sub_resp.json()["state"]["world"]["players"])
        assert session.engine.active_instructions["custom_h"] == before_inst["custom_h"]  # type: ignore[attr-defined]

        assert client.post(f"/matches/{match_id}/step", json={"ticks": 15}).status_code == 200
        stats = client.get(f"/matches/{match_id}/statistics").json()
        assert stats["home_stats"]["team_name"] == "Dream Home XI"
        assert stats["away_stats"]["team_name"] == "Dream Away XI"

        replay = MatchReplay.model_validate(client.get(f"/matches/{match_id}/replay").json())
        assert replay.metadata.home_team_name == "Dream Home XI"
        assert replay.metadata.away_team_name == "Dream Away XI"
        assert len(replay.metadata.player_profile_versions) == 23
        assert any(t.substitutions for t in replay.tick_inputs)

        # Verify replay matches bit-for-bit after a catalog reload & write replay artifact in tmp_path.
        app.state.catalog.reload()
        ver = replay_recorded_match(replay)
        assert ver.matched is True, ver.divergence_reason
        baseline_path = save_replay(replay, tmp_path / "step35_baseline_replay.json.gz")
        assert baseline_path.is_file()
