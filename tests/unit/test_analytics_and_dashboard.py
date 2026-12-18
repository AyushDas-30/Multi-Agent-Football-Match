"""Unit and offscreen UI tests for Step 24 analytics and Screen 7 Research Dashboard (§15, §17.2)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fastapi.testclient import TestClient
from PySide6.QtWidgets import QApplication

from analytics.heatmaps.generator import compute_player_heatmap, compute_team_heatmap
from analytics.passing_networks.network import build_passing_network
from analytics.player_ratings.ratings import compute_player_ratings
from analytics.reports.match_analytics import build_match_analytics_report
from analytics.xg.model import LogisticXGModel, extract_shot_features
from backend.main import create_app
from simulation.coordinates import Position2D
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.run_match import run_headless_match
from simulation.world_state import MatchPeriod
from visualization.desktop.client import BackendBridge
from visualization.desktop.main_window import FootballDesktopWindow


def test_xg_model_feature_sensitivity_and_calibration() -> None:
    pitch = Pitch()
    prior = LogisticXGModel()
    close_open = extract_shot_features(Position2D(x=97.0, y=34.0), True, pitch)
    far_wide = extract_shot_features(Position2D(x=78.0, y=10.0), True, pitch, under_pressure=True, body_part="head")
    assert prior.predict(close_open).xg > prior.predict(far_wide).xg

    examples = [
        (extract_shot_features(Position2D(x=98.0, y=34.0), True, pitch), 1) for _ in range(10)
    ] + [
        (extract_shot_features(Position2D(x=75.0, y=12.0), True, pitch, under_pressure=True), 0)
        for _ in range(10)
    ]
    fitted = LogisticXGModel.fit(examples, source="synthetic_test_shots")
    assert fitted.metadata.sample_count == 20
    assert fitted.metadata.brier_score is not None and fitted.metadata.brier_score < 0.25
    assert fitted.predict(close_open).xg > fitted.predict(far_wide).xg


def test_heatmaps_passing_network_ratings_and_full_report() -> None:
    pitch = Pitch()
    run = run_headless_match(seed=13, max_ticks=60, hash_interval_ticks=20)
    world = run.final_world
    p_id = world.players[0].player_id
    p_hm = compute_player_heatmap((world,), p_id, pitch)
    t_hm = compute_team_heatmap((world,), world.home_team_id, pitch)
    assert p_hm.sample_count == 1
    assert max(v for row in t_hm.values for v in row) == 1.0

    home_ids = [p.player_id for p in world.players_for_team(world.home_team_id)]
    synth_events = (
        MatchEvent(
            event_id="p1",
            tick=1,
            match_time_seconds=0.05,
            period=MatchPeriod.FIRST_HALF,
            event_type=MatchEventType.PASS,
            team_id=world.home_team_id,
            player_id=home_ids[2],
            target_player_id=home_ids[6],
            start_position=Position2D(x=25.0, y=34.0),
            end_position=Position2D(x=52.0, y=34.0),
            outcome=EventOutcome.SUCCESS,
        ),
        MatchEvent(
            event_id="s1",
            tick=2,
            match_time_seconds=0.10,
            period=MatchPeriod.FIRST_HALF,
            event_type=MatchEventType.SHOT,
            team_id=world.home_team_id,
            player_id=home_ids[6],
            start_position=Position2D(x=92.0, y=34.0),
            outcome=EventOutcome.SAVED,
        ),
        MatchEvent(
            event_id="t1",
            tick=3,
            match_time_seconds=0.15,
            period=MatchPeriod.FIRST_HALF,
            event_type=MatchEventType.TACKLE,
            team_id=world.home_team_id,
            player_id=home_ids[1],
            outcome=EventOutcome.SUCCESS,
        ),
    )
    net = build_passing_network(synth_events, world.home_team_id)
    assert net.total_completed_links == 1
    assert net.edges[0].source_player_id == home_ids[2]
    assert net.edges[0].target_player_id == home_ids[6]

    ratings = compute_player_ratings(world.players, synth_events)
    def_rating = next(r for r in ratings if r.player_id == home_ids[1])
    assert def_rating.defensive_score > 0.0
    assert 1.0 <= def_rating.overall_rating <= 10.0

    report = build_match_analytics_report(world, synth_events, (world,), pitch=pitch)
    assert report.home_analytics.progressive_passes == 1
    assert report.home_analytics.xg > 0.0
    assert report.home_analytics.xa > 0.0
    assert len(report.shot_map) == 1
    assert len(report.player_ratings) == 22


def test_analytics_rest_endpoint_and_screen_seven_dashboard(tmp_path: Path) -> None:
    app = create_app(data_dir="data", results_dir="experiments/results", reports_dir="experiments/reports")
    with TestClient(app) as client:
        exps = client.get("/experiments")
        assert exps.status_code == 200
        if Path("experiments/results/e1_to_e8_suite.json").exists():
            assert any(item["experiment_id"] == "suite_e1_to_e8" for item in exps.json())

        created = client.post("/matches", json={"match_id": "an_match", "seed": 5, "max_ticks": 40})
        assert created.status_code == 200
        client.post("/matches/an_match/step", json={"ticks": 10})
        an_resp = client.get("/matches/an_match/analytics")
        assert an_resp.status_code == 200
        body = an_resp.json()
        assert body["match_id"] == "an_match"
        assert len(body["player_ratings"]) == 22

    qt_app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(
        data_dir="data",
        results_dir="experiments/results",
        presets_path=tmp_path / "presets.json",
    )
    win = FootballDesktopWindow(bridge=bridge)
    try:
        win.resize(1200, 780)
        # Screen 7 Research Dashboard mounts and renders bar chart cleanly.
        win.navigate_to(6)
        assert win.stack.currentIndex() == 6
        if Path("experiments/results/e1_to_e8_suite.json").exists():
            assert win.research_screen.exp_combo.count() >= 1
            assert win.research_screen.arms_table.rowCount() >= 1
        chart_pix = win.research_screen.chart.grab()
        assert not chart_pix.isNull()

        # Screen 6 Analytics tab populates from live match.
        from backend.api.schemas.api_models import MatchCreateRequest

        st = bridge.create_match(MatchCreateRequest(match_id="ui_an_match", seed=7, max_ticks=40))
        bridge.step_match(st.match_id, ticks=6)
        win._open_match_report(st.match_id)
        assert win.report_screen.ratings_table.rowCount() == 22
        for idx in range(win.report_screen.analytics_mode_combo.count()):
            win.report_screen.analytics_mode_combo.setCurrentIndex(idx)
            assert not win.report_screen.analytics_canvas.grab().isNull()
    finally:
        win.close()
        bridge.close()
        qt_app.processEvents()
