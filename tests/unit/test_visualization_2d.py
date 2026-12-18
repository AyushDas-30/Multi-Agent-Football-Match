"""Unit and offscreen Pygame tests for Step 12 2D match visualization (§17.3, §18)."""

from __future__ import annotations

from pathlib import Path
import time

import pygame
import pytest

from simulation.ball_state import BallPossessionState, BallState
from simulation.coordinates import Position2D
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.replay.recorder import save_replay
from simulation.run_match import run_headless_match
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)
from tactics.formations import create_twenty_two_players
from visualization.pygame_viewer.app import main, run_live_viewer, run_replay_viewer
from visualization.pygame_viewer.hud import build_hud_snapshot
from visualization.pygame_viewer.projection import PitchTransform, ViewportConfig
from visualization.pygame_viewer.renderer import PygameMatchRenderer
from visualization.replay.playback import (
    PLAYBACK_SPEED_FACTORS,
    PlaybackController,
    build_replay_trace,
    interpolate_world_for_display,
    is_continuous_display_transition,
)


def test_pitch_transform_preserves_aspect_ratio_and_north_up_cartesian_convention() -> None:
    pitch = Pitch()
    viewport = ViewportConfig(window_width=1240, window_height=760)
    transform = PitchTransform(pitch=pitch, viewport=viewport)

    sw_px = transform.world_to_screen(Position2D(x=0.0, y=0.0))
    nw_px = transform.world_to_screen(Position2D(x=0.0, y=pitch.width_m))
    se_px = transform.world_to_screen(Position2D(x=pitch.length_m, y=0.0))

    assert sw_px[0] == nw_px[0]
    assert nw_px[1] < sw_px[1]
    assert se_px[0] > sw_px[0]
    ratio = transform.pitch_pixel_width / transform.pitch_pixel_height
    assert abs(ratio - (pitch.length_m / pitch.width_m)) < 0.03
    assert transform.ball_radius_px(3.0) > transform.ball_radius_px(0.0)


def test_playback_controller_pause_and_speed_stepping() -> None:
    controller = PlaybackController(initial_speed=1.0, paused=False)
    assert controller.speed == 1.0
    assert controller.advance_elapsed(0.05, 0.05) == 1

    assert controller.toggle_pause() is True
    assert controller.advance_elapsed(0.10, 0.05) == 0
    assert controller.toggle_pause() is False

    assert controller.step_speed_up() == 2.0
    assert controller.advance_elapsed(0.05, 0.05) == 2
    assert controller.step_speed_down() == 1.0
    assert controller.step_speed_down() == 0.5
    assert controller.set_speed(4.0) == PLAYBACK_SPEED_FACTORS[-1]

    with pytest.raises(ValueError):
        controller.set_speed(3.0)


def test_build_replay_trace_matches_authoritative_replay_snapshots_and_events() -> None:
    match_res = run_headless_match(seed=12, max_ticks=30, hash_interval_ticks=15)
    assert match_res.replay is not None

    frames = build_replay_trace(match_res.replay)
    assert len(frames) == 31
    assert frames[0].frame_index == 0
    assert frames[0].world == match_res.replay.initial_world
    assert frames[-1].world == match_res.replay.final_world
    assert frames[-1].world.tick == 30


def test_hud_snapshot_renders_score_clock_possession_and_events() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    carrier = players[9]
    world = WorldState(
        match_id="hud_test",
        tick=25,
        simulation_time_seconds=65.0,
        clock=MatchClockState(
            period=MatchPeriod.FIRST_HALF,
            period_elapsed_seconds=65.0,
            total_elapsed_seconds=65.0,
            nominal_half_seconds=2700.0,
        ),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        home_score=2,
        away_score=1,
        players=players,
        ball=BallState(
            x=carrier.x,
            y=carrier.y,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id=carrier.player_id,
            last_touch_player_id=carrier.player_id,
            last_touch_team_id="home",
        ),
    )
    goal_evt = MatchEvent(
        event_id="goal_25",
        tick=25,
        match_time_seconds=65.0,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.GOAL,
        team_id="home",
        player_id=carrier.player_id,
        outcome=EventOutcome.GOAL,
    )

    hud = build_hud_snapshot(world, [goal_evt], paused=True, speed=2.0)
    assert hud.score_text == "HOME 2 - 1 AWAY"
    assert hud.clock_text == "1H 01:05"
    assert carrier.player_id in hud.possession_text
    assert hud.playback_text == "PAUSED | 2.00x"
    assert hud.event_lines == (f"01:05 GOAL [{carrier.player_id}]",)


def test_pygame_renderer_draws_offscreen_surface_without_mutating_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    result = run_headless_match(seed=19, max_ticks=12, record_replay=False)
    world_before = result.final_world.model_copy(deep=True)
    viewport = ViewportConfig(window_width=1024, window_height=640)

    pygame.init()
    try:
        surface = pygame.Surface((viewport.window_width, viewport.window_height))
        renderer = PygameMatchRenderer(pitch=Pitch(), viewport=viewport)
        hud = renderer.render_frame(
            surface,
            result.final_world,
            result.events[-5:],
            paused=False,
            speed=1.0,
        )
        assert hud.score_text == "HOME 0 - 0 AWAY"
        ball_px = renderer.transform.world_to_screen(result.final_world.ball.position)
        assert surface.get_at(ball_px)[:3] == (250, 250, 250)
        pitch_corner_px = renderer.transform.world_to_screen(Position2D(x=10.0, y=10.0))
        assert surface.get_at(pitch_corner_px)[:3] != (18, 24, 30)
    finally:
        pygame.quit()

    assert result.final_world == world_before


def test_live_and_replay_viewers_render_headless_frames_and_cli_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    match_res = run_headless_match(seed=5, max_ticks=15, hash_interval_ticks=5)
    assert match_res.replay is not None

    replay_count, last_frame_idx = run_replay_viewer(
        match_res.replay,
        initial_speed=2.0,
        paused=False,
        headless_frames=4,
    )
    assert replay_count == 4
    assert last_frame_idx > 0

    live_count, live_tick = run_live_viewer(
        seed=5,
        initial_speed=1.0,
        paused=False,
        headless_frames=3,
    )
    assert live_count == 3
    assert live_tick >= 2

    replay_file = save_replay(match_res.replay, tmp_path / "viewer_test.json.gz")
    assert main(["--replay", str(replay_file), "--headless-frames", "2", "--paused"]) == 0
    assert main(["--seed", "5", "--headless-frames", "2"]) == 0


def test_playback_interpolation_smoothness_at_025x_and_05x_without_mutating_state() -> None:
    match_res = run_headless_match(seed=42, max_ticks=15, hash_interval_ticks=5)
    assert match_res.replay is not None
    frames = build_replay_trace(match_res.replay)
    sim_dt = match_res.replay.metadata.dt_seconds
    baseline_final_world = match_res.replay.final_world.model_copy(deep=True)

    # Check smooth progression between two consecutive live ticks (where players/ball move).
    pair = next(
        (frames[i].world, frames[i + 1].world)
        for i in range(len(frames) - 1)
        if frames[i].world.play_phase == MatchPlayPhase.LIVE
        and frames[i + 1].world.play_phase == MatchPlayPhase.LIVE
        and (
            frames[i].world.ball.x != frames[i + 1].world.ball.x
            or any(
                a.x != b.x or a.y != b.y
                for a, b in zip(frames[i].world.players, frames[i + 1].world.players)
            )
        )
    )
    prev_w, next_w = pair

    for speed, expected_subframes in ((0.25, 12), (0.5, 6)):
        controller = PlaybackController(initial_speed=speed, paused=False)
        alphas: list[float] = []
        moved_xs: list[float] = []
        for _ in range(expected_subframes):
            alphas.append(controller.interpolation_alpha(sim_dt))
            interp = interpolate_world_for_display(prev_w, next_w, alphas[-1])
            moved_xs.append(sum(p.x for p in interp.players) + interp.ball.x)
            steps = controller.advance_elapsed(1.0 / 60.0, sim_dt)
            if steps > 0:
                break
        assert len(alphas) == expected_subframes
        assert alphas[0] == 0.0
        assert all(alphas[idx] < alphas[idx + 1] for idx in range(len(alphas) - 1))
        assert moved_xs[0] != moved_xs[-1]

    assert frames[-1].world == baseline_final_world


def test_playback_interpolation_resets_on_seeks_restarts_and_period_jumps() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    live_a = WorldState(
        match_id="jump_test",
        tick=10,
        simulation_time_seconds=0.5,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=0.5, total_elapsed_seconds=0.5),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        players=players,
        ball=BallState(x=52.5, y=34.0, possession_state=BallPossessionState.FREE),
    )
    half_time_b = live_a.model_copy(
        update={
            "tick": 11,
            "clock": live_a.clock.model_copy(update={"period": MatchPeriod.HALF_TIME}),
        }
    )
    restart_c = live_a.model_copy(
        update={
            "tick": 11,
            "play_phase": MatchPlayPhase.RESTART,
            "restart": RestartState(
                restart_type=RestartType.THROW_IN,
                team_id="home",
                spot=Position2D(x=30.0, y=0.0),
            ),
            "ball": BallState(x=30.0, y=0.0, possession_state=BallPossessionState.DEAD),
        }
    )

    assert is_continuous_display_transition(live_a, half_time_b) is False
    assert is_continuous_display_transition(live_a, restart_c) is False
    assert interpolate_world_for_display(live_a, half_time_b, 0.5) == live_a
    assert interpolate_world_for_display(live_a, restart_c, 0.5) == live_a

    # Wrapping facing_angle across +/-pi must rotate shortest way cleanly.
    p_a = players[0].model_copy(update={"facing_angle": 3.0})
    p_b = players[0].model_copy(update={"facing_angle": -3.0})
    wrap_a = live_a.model_copy(update={"players": (p_a,) + live_a.players[1:]})
    wrap_b = live_a.model_copy(update={"tick": 11, "players": (p_b,) + live_a.players[1:]})
    mid_wrap = interpolate_world_for_display(wrap_a, wrap_b, 0.5)
    assert abs(abs(mid_wrap.players[0].facing_angle) - 3.14159265) < 0.01

    # Seek/reset discards sub-tick accumulator.
    ctrl = PlaybackController(initial_speed=0.25)
    ctrl.advance_elapsed(1.0 / 60.0, 0.05)
    assert ctrl.interpolation_alpha(0.05) > 0.0
    ctrl.reset_interpolation()
    assert ctrl.interpolation_alpha(0.05) == 0.0


def test_measure_frame_times_at_1x_and_4x_playback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    match_res = run_headless_match(seed=42, max_ticks=60, hash_interval_ticks=20)
    assert match_res.replay is not None

    for speed in (1.0, 4.0):
        t0 = time.perf_counter()
        rendered, _ = run_replay_viewer(
            match_res.replay,
            initial_speed=speed,
            headless_frames=30,
            fixed_frame_dt_seconds=1.0 / 60.0,
        )
        avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, rendered)
        assert rendered == 30
        assert avg_ms < 100.0
