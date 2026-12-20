"""Unit and integration tests for Step 28 squad registrations, transfers, loans, and eligibility."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.main import create_app
from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.registrations import (
    ClubRegistrationRecord,
    PlayerAvailabilityRecord,
    PlayerRegistrationRecord,
    SquadRegistrationStore,
    TransferRecord,
    load_squad_registrations,
    save_squad_registrations,
)
from player_model.ingestion.registry import PlayerIdentityRegistry, save_identity_registry
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.player_state import PlayerRole


def _make_squad(team_id: str, team_name: str, competition: str, season: str, size: int = 13) -> list[PlayerProfile]:
    prov = DataProvenance(
        provider="statsbomb",
        source_url_or_id=f"test:{team_id}:{season}",
        retrieval_date="2026-12-19",
        competition=competition,
        season=season,
        data_version="1.0",
        license_reference="test-fixture",
        is_synthetic_test_fixture=True,
    )
    out: list[PlayerProfile] = []
    for idx in range(size):
        pid = f"{team_id}_p{idx:02d}"
        role = PlayerRole.GK if idx == 0 else PlayerRole.CM
        raw = RawSeasonStatsRecord(
            player_id=pid,
            team_id=team_id,
            competition=competition,
            season=season,
            minutes_played=900.0,
            appearances=10,
            starts=10,
        )
        feat = PlayerFeatureRow(
            player_id=pid,
            team_id=team_id,
            competition=competition,
            season=season,
            minutes_played=900.0,
            appearances=10,
        )
        out.append(
            PlayerProfile(
                player_id=pid,
                player_name=f"{team_name} {idx:02d}",
                team_id=team_id,
                team_name=team_name,
                season=season,
                competition=competition,
                position=role.value.upper(),
                canonical_role=role,
                primary_position=role.value.upper(),
                minutes_played=900.0,
                raw_statistics=raw,
                feature_row=feat,
                data_quality=ProfileDataQuality(
                    sample_confidence=0.8,
                    minutes_played=900.0,
                    smoothing_k_minutes=450.0,
                    is_synthetic_test_fixture=True,
                ),
                source_references=prov,
            )
        )
    return out


def test_clubs_transfers_loans_bans_and_persistence(tmp_path: Path) -> None:
    store = SquadRegistrationStore()
    registry = PlayerIdentityRegistry()

    store.register_club(
        ClubRegistrationRecord(
            internal_team_id="clb_a",
            team_name="Club A",
            competition="Bundesliga",
            season="2026/27",
            division_status="promoted",
            previous_competition="2. Bundesliga",
            registered_from=date(2026, 7, 1),
        )
    )
    store.register_club(
        ClubRegistrationRecord(
            internal_team_id="clb_b",
            team_name="Club B",
            competition="Bundesliga",
            season="2026/27",
            division_status="retained",
            registered_from=date(2026, 7, 1),
        )
    )
    store.register_club(
        ClubRegistrationRecord(
            internal_team_id="clb_rel",
            team_name="Relegated FC",
            competition="Bundesliga",
            season="2026/27",
            division_status="relegated",
        )
    )
    assert len(store.list_clubs(competition="Bundesliga", division_status="promoted")) == 1
    assert store.is_club_eligible("clb_rel", "Bundesliga", "2026/27", date(2026, 10, 1))[0] is False

    store.register_player(
        PlayerRegistrationRecord(
            internal_player_id="ply_1",
            internal_team_id="clb_a",
            competition="Bundesliga",
            season="2026/27",
            registered_from=date(2026, 7, 1),
        )
    )
    transfer = TransferRecord(
        internal_player_id="ply_1",
        from_team_id="clb_a",
        to_team_id="clb_b",
        competition="Bundesliga",
        season="2026/27",
        effective_date=date(2027, 1, 15),
        end_date=date(2027, 6, 30),
        transfer_kind="loan",
    )
    store.apply_transfer(transfer, registry=registry)
    store.apply_transfer(transfer, registry=registry)  # Idempotent.
    assert len(store.list_transfers(internal_player_id="ply_1")) == 1

    # Before transfer: eligible at Club A, ineligible at Club B.
    pre_a = store.validate_match_selection("clb_a", "Bundesliga", "2026/27", date(2027, 1, 14), starters=["ply_1"])
    pre_b = store.validate_match_selection("clb_b", "Bundesliga", "2026/27", date(2027, 1, 14), starters=["ply_1"])
    assert pre_a.valid is True
    assert pre_b.valid is False

    # After transfer: ineligible at Club A, eligible (as loan) at Club B.
    post_a = store.validate_match_selection("clb_a", "Bundesliga", "2026/27", date(2027, 1, 15), starters=["ply_1"])
    post_b = store.validate_match_selection("clb_b", "Bundesliga", "2026/27", date(2027, 1, 15), starters=["ply_1"])
    assert post_a.valid is False
    assert post_b.valid is True
    loan_reg = store.get_player_registrations("ply_1", team_id="clb_b", on_date=date(2027, 2, 1))[0]
    assert loan_reg.registration_type == "loan" and loan_reg.loan_from_team_id == "clb_a"
    assert registry.active_club_on("ply_1", date(2027, 2, 1)).internal_team_id == "clb_b"  # type: ignore[union-attr]

    # Injury blocks during window; cleared suspension (matches_remaining=0) does not.
    store.record_availability(
        PlayerAvailabilityRecord(
            internal_player_id="ply_1",
            status="injured",
            reason="Hamstring strain",
            unavailable_from=date(2027, 2, 1),
            unavailable_until=date(2027, 2, 14),
        )
    )
    store.record_availability(
        PlayerAvailabilityRecord(
            internal_player_id="ply_1",
            status="suspended",
            reason="Yellow card accumulation",
            unavailable_from=date(2027, 2, 15),
            matches_remaining=0,
        )
    )
    inj_rep = store.validate_match_selection("clb_b", "Bundesliga", "2026/27", date(2027, 2, 10), starters=["ply_1"])
    fit_rep = store.validate_match_selection("clb_b", "Bundesliga", "2026/27", date(2027, 2, 20), starters=["ply_1"])
    assert inj_rep.valid is False and "injured" in inj_rep.ineligible_players["ply_1"][0]
    assert fit_rep.valid is True

    # Duplicates and substitute limit rejected.
    dup_rep = store.validate_match_selection(
        "clb_b",
        "Bundesliga",
        "2026/27",
        date(2027, 2, 20),
        starters=["ply_1", "ply_1"],
        substitutes=["ply_1", "s1", "s2", "s3", "s4", "s5", "s6", "s7"],
    )
    assert dup_rep.valid is False and len(dup_rep.errors) >= 3

    for fname in ("regs.json", "regs.json.gz"):
        saved = save_squad_registrations(store, tmp_path / fname)
        loaded = load_squad_registrations(saved)
        assert loaded.validate_match_selection("clb_b", "Bundesliga", "2026/27", date(2027, 2, 20), starters=["ply_1"]).valid is True


def test_api_eligibility_and_preview_transfer_and_injury(tmp_path: Path) -> None:
    bay = _make_squad("bay", "FC Bayern", "Bundesliga", "2026/27", size=13)
    lev = _make_squad("lev", "Bayer Leverkusen", "Bundesliga", "2026/27", size=13)
    cohort = PlayerProfileCohort(
        competition="Bundesliga",
        season="2026/27",
        config=ProfileGenerationConfig(),
        source_references=bay[0].source_references,
        profiles=tuple(bay + lev),
    )
    save_player_profiles(cohort, tmp_path / "profiles" / "bundesliga_2026_27")

    registry = PlayerIdentityRegistry()
    store = SquadRegistrationStore()
    for tid, name in (("bay", "FC Bayern"), ("lev", "Bayer Leverkusen")):
        store.register_club(
            ClubRegistrationRecord(
                internal_team_id=tid,
                team_name=name,
                competition="Bundesliga",
                season="2026/27",
                division_status="retained",
                registered_from=date(2026, 7, 1),
            )
        )
    for prof in bay + lev:
        store.register_player(
            PlayerRegistrationRecord(
                internal_player_id=prof.player_id,
                internal_team_id=prof.team_id,
                competition="Bundesliga",
                season="2026/27",
                registered_from=date(2026, 7, 1),
            )
        )
    # Transfer bay_p05 -> lev on 2027-01-15; suspend lev_p02 during October.
    store.apply_transfer(
        TransferRecord(
            internal_player_id="bay_p05",
            from_team_id="bay",
            to_team_id="lev",
            competition="Bundesliga",
            season="2026/27",
            effective_date=date(2027, 1, 15),
        ),
        registry=registry,
        to_team_name="Bayer Leverkusen",
    )
    store.record_availability(
        PlayerAvailabilityRecord(
            internal_player_id="lev_p02",
            status="suspended",
            reason="Red card ban",
            unavailable_from=date(2026, 10, 1),
            unavailable_until=date(2026, 10, 20),
        )
    )
    save_identity_registry(registry, tmp_path / "profiles" / "identity_registry.json")
    save_squad_registrations(store, tmp_path / "profiles" / "squad_registrations.json")

    bay_xi = [f"bay_p{i:02d}" for i in range(11)]
    lev_xi = [f"lev_p{i:02d}" for i in range(11)]

    with TestClient(create_app(data_dir=tmp_path)) as client:
        # Eligibility endpoint shows suspended player on 2026-10-10.
        elig = client.get(
            "/teams/lev/eligibility",
            params={"competition": "Bundesliga", "season": "2026/27", "on_date": "2026-10-10"},
        )
        assert elig.status_code == 200
        assert "lev_p02" in elig.json()["ineligible_players"]

        # Before transfer: bay_p05 valid for bay (if lev_p02 not picked).
        pre = client.post(
            "/matches/preview",
            json={
                "competition": "Bundesliga",
                "season": "2026/27",
                "match_date": "2026-10-25",
                "home": {"team_id": "bay", "formation": "4-3-3", "player_ids": bay_xi, "substitute_ids": ["bay_p11"]},
                "away": {"team_id": "lev", "formation": "4-3-3", "player_ids": lev_xi, "substitute_ids": ["lev_p11"]},
            },
        )
        assert pre.status_code == 200 and pre.json()["valid"] is True

        # Suspended starter rejected on 2026-10-10.
        banned = client.post(
            "/matches/preview",
            json={
                "competition": "Bundesliga",
                "season": "2026/27",
                "match_date": "2026-10-10",
                "home": {"team_id": "bay", "formation": "4-3-3", "player_ids": bay_xi},
                "away": {"team_id": "lev", "formation": "4-3-3", "player_ids": lev_xi},
            },
        )
        assert banned.json()["valid"] is False
        assert any("suspended" in err for err in banned.json()["errors"])

        # After transfer: bay_p05 rejected for bay on 2027-02-01.
        post = client.post(
            "/matches/preview",
            json={
                "competition": "Bundesliga",
                "season": "2026/27",
                "match_date": "2027-02-01",
                "home": {"team_id": "bay", "formation": "4-3-3", "player_ids": bay_xi},
                "away": {"team_id": "lev", "formation": "4-3-3", "player_ids": lev_xi},
            },
        )
        assert post.json()["valid"] is False
        assert any("bay_p05" in err for err in post.json()["errors"])

        # Duplicate substitute rejected.
        dup_sub = client.post(
            "/matches/preview",
            json={
                "competition": "Bundesliga",
                "season": "2026/27",
                "match_date": "2026-10-25",
                "home": {"team_id": "bay", "formation": "4-3-3", "player_ids": bay_xi, "substitute_ids": ["bay_p05", "bay_p11", "bay_p11"]},
                "away": {"team_id": "lev", "formation": "4-3-3", "player_ids": lev_xi},
            },
        )
        assert dup_sub.json()["valid"] is False
        assert len(dup_sub.json()["errors"]) >= 2
