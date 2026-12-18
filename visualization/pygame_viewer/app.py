"""Interactive live and replay Pygame viewer application and CLI (§17.3, §18)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pygame

from simulation.config import SimulationConfig
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.replay.period_transition import prepare_second_half_world
from simulation.replay.recorder import load_replay
from simulation.replay.schemas import MatchReplay
from simulation.run_match import setup_match_engine
from simulation.world_state import MatchPeriod, MatchPlayPhase
from tactics.formations import FormationName
from visualization.pygame_viewer.projection import ViewportConfig
from visualization.pygame_viewer.renderer import PygameMatchRenderer
from visualization.replay.playback import (
    DEFAULT_EVENT_HISTORY_WINDOW,
    PlaybackController,
    PlaybackFrame,
    build_replay_trace,
    interpolate_world_for_display,
    is_continuous_display_transition,
)


def _init_surface(viewport: ViewportConfig, headless: bool) -> pygame.Surface:
    pygame.init()
    if headless:
        return pygame.Surface((viewport.window_width, viewport.window_height))
    pygame.display.set_caption("22-Agent Football Simulation - 2D Match Viewer")
    return pygame.display.set_mode((viewport.window_width, viewport.window_height))


def _handle_common_key(
    event: pygame.event.Event,
    controller: PlaybackController,
) -> tuple[bool, int, bool]:
    """Process universal viewer controls; returns (should_quit, frame_delta, reset)."""
    if event.type == pygame.QUIT:
        return True, 0, False
    if event.type != pygame.KEYDOWN:
        return False, 0, False
    if event.key in {pygame.K_q, pygame.K_ESCAPE}:
        return True, 0, False
    if event.key in {pygame.K_SPACE, pygame.K_p}:
        controller.toggle_pause()
    elif event.key in {pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET, pygame.K_UP}:
        controller.step_speed_up()
    elif event.key in {pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET, pygame.K_DOWN}:
        controller.step_speed_down()
    elif event.key == pygame.K_RIGHT:
        return False, 1, False
    elif event.key == pygame.K_LEFT:
        return False, -1, False
    elif event.key == pygame.K_r:
        return False, 0, True
    return False, 0, False


def _advance_replay_index(
    current_index: int,
    total_frames: int,
    controller: PlaybackController,
    real_dt_seconds: float,
    sim_dt_seconds: float,
    manual_delta: int,
    reset_requested: bool,
    frames: tuple[PlaybackFrame, ...] | None = None,
) -> int:
    if reset_requested:
        controller.reset_interpolation()
        return 0
    if controller.paused and manual_delta != 0:
        controller.reset_interpolation()
        return max(0, min(total_frames - 1, current_index + manual_delta))
    steps = controller.advance_elapsed(real_dt_seconds, sim_dt_seconds)
    next_index = min(total_frames - 1, current_index + steps)
    if next_index != current_index and frames is not None:
        if not is_continuous_display_transition(
            frames[next_index - 1].world, frames[next_index].world
        ):
            controller.reset_interpolation()
    return next_index


def _replay_display_world(
    frames: tuple[PlaybackFrame, ...],
    frame_index: int,
    controller: PlaybackController,
    sim_dt_seconds: float,
) -> WorldState:
    current = frames[frame_index].world
    if controller.paused or frame_index + 1 >= len(frames):
        return current
    alpha = controller.interpolation_alpha(sim_dt_seconds)
    return interpolate_world_for_display(current, frames[frame_index + 1].world, alpha)


def _poll_viewer_controls(
    controller: PlaybackController,
) -> tuple[bool, int, bool]:
    should_quit = False
    manual_delta = 0
    reset_requested = False
    for event in pygame.event.get():
        quit_now, delta, reset = _handle_common_key(event, controller)
        should_quit = should_quit or quit_now
        manual_delta += delta
        reset_requested = reset_requested or reset
    return should_quit, manual_delta, reset_requested


def _resolve_frame_dt(
    clock: pygame.time.Clock,
    fps_limit: int,
    fixed_frame_dt_seconds: float | None,
) -> float:
    if fixed_frame_dt_seconds is not None:
        return fixed_frame_dt_seconds
    return clock.tick(fps_limit) / 1000.0


def run_replay_viewer(
    replay: MatchReplay,
    *,
    initial_speed: float = 1.0,
    paused: bool = False,
    viewport: ViewportConfig | None = None,
    headless_frames: int | None = None,
    fixed_frame_dt_seconds: float | None = None,
) -> tuple[int, int]:
    """Play back a recorded MatchReplay with pause, speed, and 60 FPS interpolation."""
    active_viewport = viewport or ViewportConfig()
    surface = _init_surface(active_viewport, headless=headless_frames is not None)
    renderer = PygameMatchRenderer(
        pitch=Pitch(config=replay.metadata.config.pitch), viewport=active_viewport
    )
    frames: tuple[PlaybackFrame, ...] = build_replay_trace(replay)
    controller = PlaybackController(initial_speed=initial_speed, paused=paused)
    sim_dt = replay.metadata.dt_seconds
    clock = pygame.time.Clock()
    frame_index = 0
    rendered_count = 0

    try:
        while True:
            real_dt = _resolve_frame_dt(clock, active_viewport.fps_limit, fixed_frame_dt_seconds)
            should_quit, manual_delta, reset_req = _poll_viewer_controls(controller)
            if should_quit:
                break
            display_world = _replay_display_world(frames, frame_index, controller, sim_dt)
            renderer.render_frame(
                surface,
                display_world,
                frames[frame_index].recent_events,
                paused=controller.paused,
                speed=controller.speed,
            )
            if headless_frames is None:
                pygame.display.flip()
            rendered_count += 1
            if headless_frames is not None and rendered_count >= headless_frames:
                break
            step_dt = (
                real_dt
                if fixed_frame_dt_seconds is not None
                else (max(sim_dt, real_dt) if headless_frames is not None else real_dt)
            )
            frame_index = _advance_replay_index(
                frame_index,
                len(frames),
                controller,
                step_dt,
                sim_dt,
                manual_delta,
                reset_req,
                frames=frames,
            )
    finally:
        pygame.quit()
    return rendered_count, frame_index


def _step_live_tick(engine, pitch, home_formation, away_formation, recent_events: list[MatchEvent]):
    if engine.world.play_phase == MatchPlayPhase.FULL_TIME:
        return engine.world
    if engine.world.clock.period == MatchPeriod.HALF_TIME:
        second_half = prepare_second_half_world(
            engine.world, pitch, home_formation, away_formation
        )
        engine.apply_external_world_update(second_half.world)
        recent_events.extend(second_half.events)
    recent_events.extend(engine.step().events)
    return engine.world


def run_live_viewer(
    *,
    seed: int = 42,
    config: SimulationConfig | None = None,
    nominal_half_seconds: float | None = None,
    home_formation: FormationName = FormationName.FOUR_THREE_THREE,
    away_formation: FormationName = FormationName.FOUR_FOUR_TWO,
    initial_speed: float = 1.0,
    paused: bool = False,
    viewport: ViewportConfig | None = None,
    headless_frames: int | None = None,
    fixed_frame_dt_seconds: float | None = None,
) -> tuple[int, int]:
    """Run a 22-agent live match with at most one tick of display interpolation delay."""
    active_config = (config or SimulationConfig()).model_copy(update={"seed": seed})
    active_viewport = viewport or ViewportConfig()
    surface = _init_surface(active_viewport, headless=headless_frames is not None)
    pitch, initial_world, engine = setup_match_engine(
        match_id=f"live_seed_{seed}",
        config=active_config,
        nominal_half_seconds=nominal_half_seconds,
        home_team_id="home",
        away_team_id="away",
        home_formation=home_formation,
        away_formation=away_formation,
        home_instruction=None,
        away_instruction=None,
    )
    renderer = PygameMatchRenderer(pitch=pitch, viewport=active_viewport)
    controller = PlaybackController(initial_speed=initial_speed, paused=paused)
    sim_dt = active_config.timing.dt_seconds
    recent_events: list[MatchEvent] = []
    # Buffer at most one tick ahead so display interpolates smoothly between prev -> curr.
    prev_world = initial_world
    curr_world = _step_live_tick(engine, pitch, home_formation, away_formation, recent_events)
    clock = pygame.time.Clock()
    rendered_count = 0

    try:
        while True:
            real_dt = _resolve_frame_dt(clock, active_viewport.fps_limit, fixed_frame_dt_seconds)
            should_quit, _, reset_req = _poll_viewer_controls(controller)
            if should_quit:
                break
            if reset_req:
                controller.reset_interpolation()

            display_world = (
                prev_world
                if controller.paused
                else interpolate_world_for_display(
                    prev_world, curr_world, controller.interpolation_alpha(sim_dt)
                )
            )
            renderer.render_frame(
                surface,
                display_world,
                recent_events[-DEFAULT_EVENT_HISTORY_WINDOW:],
                paused=controller.paused,
                speed=controller.speed,
            )
            if headless_frames is None:
                pygame.display.flip()
            rendered_count += 1
            if headless_frames is not None and rendered_count >= headless_frames:
                break

            step_dt = (
                fixed_frame_dt_seconds
                if fixed_frame_dt_seconds is not None
                else (sim_dt if headless_frames is not None else real_dt)
            )
            for _ in range(controller.advance_elapsed(step_dt, sim_dt)):
                next_world = _step_live_tick(
                    engine, pitch, home_formation, away_formation, recent_events
                )
                prev_world, curr_world = curr_world, next_world
                if not is_continuous_display_transition(prev_world, curr_world):
                    controller.reset_interpolation()
    finally:
        pygame.quit()
    return rendered_count, prev_world.tick


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pygame 2D viewer for 22-agent matches.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for live simulation mode.")
    parser.add_argument("--replay", type=Path, default=None, help="Path to .json/.json.gz replay.")
    parser.add_argument(
        "--half-seconds",
        type=float,
        default=None,
        help="Optional half duration override for live mode.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Initial playback speed.")
    parser.add_argument("--paused", action="store_true", help="Start paused.")
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=None,
        help="Render N offscreen frames cleanly without opening an interactive loop.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint launching live or recorded 2D Pygame match visualization."""
    args = _parse_args(argv)
    if args.replay is not None:
        replay = load_replay(args.replay)
        run_replay_viewer(
            replay,
            initial_speed=args.speed,
            paused=args.paused,
            headless_frames=args.headless_frames,
        )
        return 0
    run_live_viewer(
        seed=args.seed,
        nominal_half_seconds=args.half_seconds,
        initial_speed=args.speed,
        paused=args.paused,
        headless_frames=args.headless_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
