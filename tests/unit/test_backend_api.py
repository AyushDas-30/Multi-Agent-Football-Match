"""Unit and integration tests for Step 23 FastAPI REST and WebSocket backend (§17.1)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.schemas.api_models import MatchStreamMessage
from backend.main import create_app
from simulation.replay.player import replay_recorded_match
from simulation.replay.schemas import MatchReplay
from visualization.desktop.client import SequenceStreamTracker


def test_catalog_and_experiments_rest_endpoints(tmp_path: Path) -> None:
    app = create_app(data_dir="data", results_dir="experiments/results", reports_dir="experiments/reports")
    with TestClient(app) as client:
        comps = client.get("/competitions")
        assert comps.status_code == 200
        comp_names = [c["competition"] for c in comps.json()]
        assert "Baseline Exhibition" in comp_names

        seasons = client.get("/seasons")
        assert seasons.status_code == 200 and seasons.json()

        teams = client.get("/teams")
        assert teams.status_code == 200
        team_ids = [t["team_id"] for t in teams.json()]
        assert "home" in team_ids and "away" in team_ids

        gk_players = client.get("/teams/home/players", params={"position": "GK"})
        assert gk_players.status_code == 200
        assert len(gk_players.json()) == 1
        pid = gk_players.json()[0]["player_id"]

        detail = client.get(f"/players/{pid}")
        assert detail.status_code == 200
        assert detail.json()["summary"]["player_id"] == pid

        p_seasons = client.get(f"/players/{pid}/seasons")
        assert p_seasons.status_code == 200 and len(p_seasons.json()) >= 1

        if Path("experiments/results/e1_to_e8_suite.json").exists():
            exp_post = client.post(
                "/experiments",
                json={"experiment_id": "E1", "use_saved_results": True},
            )
            assert exp_post.status_code == 200
            exp_status = client.get("/experiments/E1")
            assert exp_status.status_code == 200
            exp_res = client.get("/experiments/E1/results")
            assert exp_res.status_code == 200
            assert exp_res.json()["results"]["experiment_id"] == "E1"

    # Empty data dir falls back cleanly to baseline exhibition teams.
    with TestClient(create_app(data_dir=tmp_path)) as empty_client:
        fallback_teams = empty_client.get("/teams")
        assert fallback_teams.status_code == 200
        assert len(fallback_teams.json()) == 2
        assert empty_client.get("/players/does_not_exist").status_code == 404


def test_match_preview_lifecycle_statistics_replay_and_websocket() -> None:
    app = create_app(data_dir="data", results_dir="experiments/results")
    with TestClient(app) as client:
        # Invalid same-team & duplicate-player preview is rejected cleanly.
        bad_prev = client.post(
            "/matches/preview",
            json={
                "home": {"team_id": "home", "formation": "4-3-3", "player_ids": ["home_00"] * 11},
                "away": {"team_id": "home", "formation": "4-4-2", "player_ids": []},
            },
        )
        assert bad_prev.status_code == 200
        assert bad_prev.json()["valid"] is False
        assert len(bad_prev.json()["errors"]) >= 2

        good_prev = client.post(
            "/matches/preview",
            json={
                "home": {"team_id": "home", "formation": "4-3-3"},
                "away": {"team_id": "away", "formation": "4-4-2"},
            },
        )
        assert good_prev.status_code == 200
        assert good_prev.json()["valid"] is True
        assert len(good_prev.json()["home_slots"]) == 11
        assert len(good_prev.json()["away_slots"]) == 11

        created = client.post(
            "/matches",
            json={
                "match_id": "api_test_match",
                "seed": 19,
                "nominal_half_seconds": 30.0,
                "max_ticks": 120,
                "policy_variant": "utility",
                "home": {"team_id": "home", "formation": "4-3-3"},
                "away": {"team_id": "away", "formation": "4-4-2"},
            },
        )
        assert created.status_code == 200
        assert created.json()["sequence_number"] == 0

        # WebSocket streams monotonic (match_id, tick, sequence_number) and recovers gaps.
        tracker = SequenceStreamTracker()
        with client.websocket_connect("/ws/matches/api_test_match") as ws:
            snap = MatchStreamMessage.model_validate_json(ws.receive_text())
            assert snap.match_id == "api_test_match"
            assert snap.is_snapshot is True
            assert tracker.apply_message(snap) == (True, False)

            ws.send_json({"action": "step", "ticks": 3})
            seqs = []
            for _ in range(3):
                msg = MatchStreamMessage.model_validate_json(ws.receive_text())
                seqs.append(msg.sequence_number)
                assert tracker.apply_message(msg) == (True, False)
            assert seqs == [1, 2, 3]

            # Gap triggers snapshot request recommendation.
            gap_msg = snap.model_copy(update={"sequence_number": 9, "is_snapshot": False})
            assert tracker.apply_message(gap_msg) == (False, True)
            ws.send_json({"action": "snapshot"})
            resync = MatchStreamMessage.model_validate_json(ws.receive_text())
            assert resync.is_snapshot is True
            assert tracker.apply_message(resync) == (True, False)

        # Pause/Resume/Stop/Tactics/Events/Stats/Replay routes behave consistently.
        resumed = client.post("/matches/api_test_match/resume")
        assert resumed.status_code == 200
        paused = client.post("/matches/api_test_match/pause")
        assert paused.status_code == 200
        tac = client.post(
            "/matches/api_test_match/tactics",
            json={"home_tactics": {"mode": "high_press", "pressing_intensity": 0.9}},
        )
        assert tac.status_code == 200
        assert tac.json()["home_tactics"]["mode"] == "high_press"

        stopped = client.post("/matches/api_test_match/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"

        evts = client.get("/matches/api_test_match/events")
        assert evts.status_code == 200
        stats = client.get("/matches/api_test_match/statistics")
        assert stats.status_code == 200
        assert len(stats.json()["player_stats"]) == 22

        replay_resp = client.get("/matches/api_test_match/replay")
        assert replay_resp.status_code == 200
        replay = MatchReplay.model_validate(replay_resp.json())
        verified = replay_recorded_match(replay)
        assert verified.matched is True
