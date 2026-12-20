"""Unit and integration tests for Step 30 dated snapshot sync, failure safety, and replay immutability."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.storage import load_ingested_dataset
from player_model.ingestion.sync import DataSnapshotSyncManager
from player_model.profiles.storage import load_player_profiles
from simulation.player_state import PlayerRole
from simulation.replay.player import replay_recorded_match
from simulation.replay.schemas import MatchReplay


def _make_team_bundle(
    *,
    home_extra_goal: bool = False,
    add_sub_player: bool = False,
    missing_gk: bool = False,
    duration_seconds: float = 5400.0,
) -> IngestedDatasetBundle:
    prov = DataProvenance(
        provider="statsbomb",
        source_url_or_id="test:bundesliga_2026_27",
        retrieval_date="2026-12-19",
        competition="Bundesliga",
        season="2026/27",
        data_version="1.0",
        license_reference="test-fixture",
        is_synthetic_test_fixture=True,
    )
    identities: list[PlayerIdentityRecord] = []
    stats: list[RawSeasonStatsRecord] = []
    home_xi: list[str] = []
    away_xi: list[str] = []

    for team_id, team_name, xi_out in (("bay", "FC Bayern", home_xi), ("lev", "Bayer Leverkusen", away_xi)):
        for i in range(11):
            pid = f"{team_id}_p{i:02d}"
            role = (PlayerRole.CM if (missing_gk and team_id == "bay" and i == 0) else (PlayerRole.GK if i == 0 else PlayerRole.CM))
            xi_out.append(pid)
            goals = 5 if (home_extra_goal and pid == "bay_p09") else 1
            identities.append(
                PlayerIdentityRecord(
                    player_id=pid,
                    player_name=f"{team_name} {i:02d}",
                    team_id=team_id,
                    team_name=team_name,
                    competition="Bundesliga",
                    season="2026/27",
                    primary_position=role.value.upper(),
                    canonical_role=role,
                )
            )
            stats.append(
                RawSeasonStatsRecord(
                    player_id=pid,
                    team_id=team_id,
                    competition="Bundesliga",
                    season="2026/27",
                    minutes_played=900.0,
                    appearances=10,
                    starts=10,
                    goals=goals,
                    passes_attempted=300,
                    passes_completed=250,
                )
            )

    if add_sub_player:
        identities.append(
            PlayerIdentityRecord(
                player_id="bay_new",
                player_name="FC Bayern New Signing",
                team_id="bay",
                team_name="FC Bayern",
                competition="Bundesliga",
                season="2026/27",
                primary_position="ST",
                canonical_role=PlayerRole.ST,
            )
        )
        stats.append(
            RawSeasonStatsRecord(
                player_id="bay_new",
                team_id="bay",
                competition="Bundesliga",
                season="2026/27",
                minutes_played=180.0,
                appearances=2,
                starts=2,
                goals=2,
                passes_attempted=40,
                passes_completed=32,
            )
        )

    events = [
        IngestedEventRecord(
            event_id="ev_1",
            match_id="m_1",
            period=1,
            timestamp_seconds=120.0,
            player_id="bay_p09",
            team_id="bay",
            event_type="Pass",
            start_x_m=50.0,
            start_y_m=34.0,
            end_x_m=62.0,
            end_y_m=34.0,
        )
    ]
    if home_extra_goal:
        events.append(
            IngestedEventRecord(
                event_id="ev_2",
                match_id="m_1",
                period=1,
                timestamp_seconds=240.0,
                player_id="bay_p09",
                team_id="bay",
                event_type="Shot",
                start_x_m=95.0,
                start_y_m=34.0,
                shot_outcome="Goal",
            )
        )

    match = IngestedMatchRecord(
        match_id="m_1",
        competition="Bundesliga",
        season="2026/27",
        home_team_id="bay",
        home_team_name="FC Bayern",
        away_team_id="lev",
        away_team_name="Bayer Leverkusen",
        home_starting_xi=tuple(home_xi),
        away_starting_xi=tuple(away_xi),
        duration_seconds=duration_seconds,
        event_count=len(events),
    )
    return IngestedDatasetBundle(
        provenance=prov,
        matches=(match,),
        identities=tuple(identities),
        season_stats=tuple(stats),
        events=tuple(events),
    )


def test_snapshot_sync_idempotency_diff_failure_offline_and_api(tmp_path: Path) -> None:
    mgr = DataSnapshotSyncManager(data_dir=tmp_path)
    source_key = "bundesliga_2026_27"

    # 1. Initial sync writes dated snapshot, active bundle, profiles, and sync status.
    base_bundle = _make_team_bundle()
    r1 = mgr.refresh(source_key, lambda: base_bundle, snapshot_date="2026-12-19", require_real_data=False)
    assert r1.status.last_attempt_status == "success"
    assert r1.regenerated_profile_count == 22
    assert r1.status.last_successful_sync_utc is not None
    first_sync_ts = r1.status.last_successful_sync_utc
    assert (tmp_path / "snapshots" / source_key / "2026-12-19" / "dataset_bundle.json.gz").is_file()

    # 2. Repeated import with duplicated entries produces no duplicates and regenerates 0 profiles.
    dup_bundle = IngestedDatasetBundle(
        provenance=base_bundle.provenance,
        matches=base_bundle.matches + base_bundle.matches,
        identities=base_bundle.identities + base_bundle.identities,
        season_stats=base_bundle.season_stats + base_bundle.season_stats,
        events=base_bundle.events + base_bundle.events,
    )
    r2 = mgr.refresh(source_key, lambda: dup_bundle, snapshot_date="2026-12-19", require_real_data=False)
    assert r2.status.last_attempt_status == "no_change"
    assert r2.regenerated_profile_count == 0
    stored_bundle = load_ingested_dataset(tmp_path / "processed" / source_key / "dataset_bundle.json.gz")
    assert len(stored_bundle.matches) == 1
    assert len(stored_bundle.identities) == 22

    # 3. Partial update regenerates only changed/added players and keeps recovery .prev files.
    updated_bundle = _make_team_bundle(home_extra_goal=True, add_sub_player=True, duration_seconds=5520.0)
    r3 = mgr.refresh(source_key, lambda: updated_bundle, snapshot_date="2026-12-20", require_real_data=False)
    assert r3.status.last_attempt_status == "success"
    assert r3.diff is not None
    assert r3.diff.changed_match_ids == ("m_1",)
    assert r3.diff.affected_player_ids == ("bay_new", "bay_p09")
    assert r3.regenerated_profile_count == 2
    assert (tmp_path / "processed" / source_key / "dataset_bundle.prev.json.gz").is_file()
    assert len(load_player_profiles(tmp_path / "profiles" / source_key / "profiles.json.gz").profiles) == 23

    # 4. Failed fetch and invalid bundle both preserve the previous snapshot & last_successful_sync_utc.
    good_hash = r3.status.active_snapshot_sha256
    good_ts = r3.status.last_successful_sync_utc

    def _boom() -> IngestedDatasetBundle:
        raise RuntimeError("Upstream 503 outage")

    r_fail = mgr.refresh(source_key, _boom, snapshot_date="2026-12-21", require_real_data=False)
    assert r_fail.status.last_attempt_status == "failed"
    assert r_fail.used_cache_fallback is True
    assert r_fail.status.active_snapshot_sha256 == good_hash
    assert r_fail.status.last_successful_sync_utc == good_ts
    assert "503" in (r_fail.status.last_error or "")

    r_bad = mgr.refresh(
        source_key,
        lambda: _make_team_bundle(missing_gk=True),
        snapshot_date="2026-12-21",
        require_real_data=False,
    )
    assert r_bad.status.last_attempt_status == "failed"
    assert r_bad.status.active_snapshot_sha256 == good_hash
    assert r_bad.status.last_successful_sync_utc == good_ts
    assert r_bad.status.last_successful_sync_utc != first_sync_ts or r3.status.last_successful_sync_utc == first_sync_ts

    # 5. Offline mode never calls fetcher and serves cached snapshot.
    called = {"flag": False}

    def _must_not_call() -> IngestedDatasetBundle:
        called["flag"] = True
        return base_bundle

    r_off = mgr.refresh(source_key, _must_not_call, offline=True)
    assert called["flag"] is False
    assert r_off.status.offline_mode is True
    assert r_off.status.last_attempt_status == "offline_cached"
    assert r_off.used_cache_fallback is True

    # 6. REST status endpoints report the last successful sync and 404 on unknown source.
    with TestClient(create_app(data_dir=tmp_path)) as client:
        all_resp = client.get("/sync/status")
        assert all_resp.status_code == 200
        assert len(all_resp.json()) == 1
        one_resp = client.get(f"/sync/status/{source_key}")
        assert one_resp.status_code == 200
        assert one_resp.json()["last_successful_sync_utc"] == good_ts
        assert one_resp.json()["offline_mode"] is True
        assert client.get("/sync/status/missing_source").status_code == 404


def test_old_replay_retains_original_inputs_after_data_refresh(tmp_path: Path) -> None:
    mgr = DataSnapshotSyncManager(data_dir=tmp_path)
    source_key = "bundesliga_2026_27"
    mgr.refresh(source_key, lambda: _make_team_bundle(), snapshot_date="2026-12-19", require_real_data=False)

    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        created = client.post(
            "/matches",
            json={
                "competition": "Bundesliga",
                "season": "2026/27",
                "seed": 77,
                "max_ticks": 60,
                "nominal_half_seconds": 30.0,
                "home": {"team_id": "bay", "formation": "4-3-3"},
                "away": {"team_id": "lev", "formation": "4-3-3"},
            },
        )
        assert created.status_code == 200
        match_id = created.json()["match_id"]
        assert client.post(f"/matches/{match_id}/step", json={"ticks": 20}).status_code == 200
        replay_json = client.get(f"/matches/{match_id}/replay").json()
        original_replay = MatchReplay.model_validate(replay_json)
        assert original_replay.metadata.player_profile_versions

        # Refresh data with updated player stats & new signing, then reload catalog.
        mgr.refresh(
            source_key,
            lambda: _make_team_bundle(home_extra_goal=True, add_sub_player=True),
            snapshot_date="2026-12-20",
            require_real_data=False,
        )
        app.state.catalog.reload()

        # Saved replay still verifies cleanly against its exact original inputs.
        verification = replay_recorded_match(original_replay)
        assert verification.matched is True
        after_replay = MatchReplay.model_validate(client.get(f"/matches/{match_id}/replay").json())
        assert after_replay.metadata.player_profile_versions == original_replay.metadata.player_profile_versions
        assert after_replay.initial_world == original_replay.initial_world
        assert after_replay.tick_inputs == original_replay.tick_inputs
