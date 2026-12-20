"""Unit and integration tests for Phase 3: Steps 36-42 and Backlog items 1, 3, and 4."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fastapi.testclient import TestClient
from PySide6.QtWidgets import QApplication
import pytest

from analytics.reports.match_analytics import build_match_analytics_from_replay
from backend.main import create_app
from scripts.diagnose_ball_movement import run_diagnostics
from simulation.actions.execution import (
    compute_first_touch_error_m,
    compute_led_pass_target,
    compute_pass_speed_for_arrival,
)
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig, SimulationConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.physics.ball import measure_kick_trajectory, step_ball_physics_substepped
from simulation.physics.possession import compute_controlled_touch
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.rules.free_kicks import (
    FREE_KICK_SETBACK_M,
    compute_free_kick_wall_positions,
    enforce_free_kick_setback,
)
from simulation.run_match import run_headless_match
from simulation.world_state import MatchPlayPhase, RestartState, RestartType, create_kickoff_world_state
from visualization.desktop.client import BackendBridge
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen


def test_step36_diagnostics_cover_six_scenarios() -> None:
    rep = run_diagnostics(Path("experiments/results/step35_baseline_replay.json.gz"))
    names = [s["scenario"] for s in rep["scenarios"]]
    assert names == ["short_pass", "long_pass", "dribble_turn", "shot", "interception", "rebound"]


def test_step37_desktop_playback_allows_zero_ticks_and_scales_with_speed() -> None:
    app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        from backend.api.schemas.api_models import MatchCreateRequest

        state = bridge.create_match(MatchCreateRequest(seed=37, max_ticks=60, nominal_half_seconds=30.0))
        viewer.bind_match(state, start_paused=False)

        # At 0.25x, a 40ms frame accumulates 10ms < 50ms -> 0 simulation steps!
        viewer.playback.set_speed(0.25)
        steps_zero = viewer._on_timer_tick(elapsed_override_s=0.04)
        assert steps_zero == 0
        assert viewer._state is not None and viewer._state.tick == 0

        # At 2.0x, a 100ms frame advances exactly 4 ticks (200ms / 50ms).
        viewer.playback.reset_interpolation()
        viewer.playback.set_speed(2.0)
        steps_fast = viewer._on_timer_tick(elapsed_override_s=0.10)
        assert steps_fast == 4
        assert viewer._state.tick == 4
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()


def test_backlog3_two_subscribers_receive_ordered_server_pushes() -> None:
    app = create_app(data_dir="data")
    received_a: list[int] = []
    received_b: list[int] = []
    with TestClient(app) as client:
        match_id = client.post("/matches", json={"seed": 19, "max_ticks": 40, "nominal_half_seconds": 30.0}).json()["match_id"]
        mgr = app.state.matches
        mgr.subscribe(match_id, lambda msg: received_a.append(msg.sequence_number))
        mgr.subscribe(match_id, lambda msg: received_b.append(msg.sequence_number))
        assert client.post(f"/matches/{match_id}/step", json={"ticks": 5}).status_code == 200
        assert received_a == [1, 2, 3, 4, 5]
        assert received_b == [1, 2, 3, 4, 5]


def test_step38_39_40_ball_calibration_controlled_touches_and_passing() -> None:
    phys = PhysicsConfig()
    traj = measure_kick_trajectory(15.0, 0.0, phys)
    assert traj["stopping_distance_m"] > 30.0
    assert traj["bounce_count"] == 0

    air_traj = measure_kick_trajectory(20.0, 8.0, phys)
    assert air_traj["max_height_m"] > 2.5
    assert air_traj["bounce_count"] >= 1

    b0 = BallState(x=20.0, y=34.0, vx=25.0, vy=0.0, possession_state=BallPossessionState.FREE)
    b1 = step_ball_physics_substepped(b0, phys, 0.05, substeps=1)
    b4 = step_ball_physics_substepped(b0, phys, 0.05, substeps=4)
    assert abs(b1.x - b4.x) < 0.05

    # Step 39: sharp 180-deg turn bounds angular step (no teleport); sprint pushes farther.
    walk_owner = PlayerState(player_id="p1", team_id="home", role=PlayerRole.CM, x=30.0, y=34.0, vx=1.0, facing_angle=math.pi, stamina=100.0, movement_constraints=MovementConstraints())
    sprint_owner = walk_owner.model_copy(update={"vx": 7.5, "facing_angle": 0.0, "stamina": 45.0})
    ball = BallState(x=30.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="p1")
    turned = compute_controlled_touch(ball, walk_owner, phys, max_turn_step_rad=0.6)
    assert turned.x > walk_owner.x  # Did not teleport behind the player to x=29.55!
    sprinted = compute_controlled_touch(ball, sprint_owner, phys, skill=0.35)
    assert distance_2d(sprinted.position, sprint_owner.position) > distance_2d(turned.position, walk_owner.position)
    assert sprinted.possession_state == BallPossessionState.FREE  # Heavy sprint touch is contestable.

    # Step 40: arrival-speed kick, leading moving target, and first-touch error monotonicity.
    v0_short = compute_pass_speed_for_arrival(10.0, 4.0, phys)
    v0_long = compute_pass_speed_for_arrival(30.0, 4.0, phys)
    assert v0_long > v0_short
    led = compute_led_pass_target(Position2D(x=20.0, y=34.0), Position2D(x=35.0, y=34.0), (0.0, 5.0), pass_speed_mps=15.0, through_lead_s=0.3)
    assert led.y > 39.0
    assert compute_first_touch_error_m(18.0, skill=0.3, fatigue=0.8, pressure_dist_m=1.0) > compute_first_touch_error_m(6.0, skill=0.9, fatigue=0.0, pressure_dist_m=5.0)


def test_step41_free_kick_setback_and_wall_placement() -> None:
    pitch = Pitch()
    spot = Position2D(x=50.0, y=34.0)
    players: list[PlayerState] = []
    for i in range(11):
        role = PlayerRole.GK if i == 0 else PlayerRole.CM
        players.append(PlayerState(player_id=f"h{i}", team_id="home", role=role, x=10.0 + i * 2.0, y=20.0, facing_angle=0.0, movement_constraints=MovementConstraints()))
        dx = 70.0 + i * 2.0
        dy = 34.0 if i == 1 else 45.0
        players.append(PlayerState(player_id=f"a{i}", team_id="away", role=role, x=dx, y=dy, facing_angle=math.pi, movement_constraints=MovementConstraints()))
    base_world = create_kickoff_world_state(
        match_id="fk_test",
        home_team_id="home",
        away_team_id="away",
        players=tuple(players),
        pitch=pitch,
        taker_id="h1",
        nominal_half_seconds=30.0,
    )
    moved_players = tuple(
        p.model_copy(update={"x": 52.0, "y": 34.0}) if p.player_id == "a1" else p
        for p in base_world.players
    )
    world = base_world.model_copy(
        update={
            "players": moved_players,
            "play_phase": MatchPlayPhase.RESTART,
            "restart": RestartState(restart_type=RestartType.FREE_KICK, team_id="home", taker_id="h1", spot=spot),
        }
    )
    enforced = enforce_free_kick_setback(world, pitch)
    moved_def = enforced.get_player("a1")
    assert moved_def is not None
    assert distance_2d(moved_def.position, spot) >= FREE_KICK_SETBACK_M - 1e-3

    wall = compute_free_kick_wall_positions(spot, Position2D(x=105.0, y=34.0), 4, pitch)
    assert len(wall) == 4
    assert all(distance_2d(pos, spot) >= FREE_KICK_SETBACK_M - 1e-3 for pos in wall)


def test_step42_backlog1_full_replay_analytics_matches_all_ticks() -> None:
    cfg = SimulationConfig(seed=42)
    res = run_headless_match(config=cfg, seed=42, max_ticks=60, nominal_half_seconds=30.0)
    rep = build_match_analytics_from_replay(res.replay)
    assert rep.tick == 60
    assert rep.home_heatmap.sample_count >= 60 * 11
    assert rep.away_heatmap.sample_count >= 60 * 11
