"""Unit tests for goal detection, pitch boundary restarts, and match clock/periods."""

import pytest

from simulation.actions import ActionLifecycleState, ActionPhase, MoveAction
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig, TimingConfig
from simulation.coordinates import Position2D
from simulation.events import MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.rules import (
    activate_pending_restart,
    check_goal_scored,
    check_pitch_boundaries,
    start_second_half,
    update_match_clock,
)
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


def _live_world_with_ball(
    ball: BallState,
    period: MatchPeriod = MatchPeriod.FIRST_HALF,
    home_attacks_positive_x: bool = True,
    nominal_half_seconds: float = 10.0,
    stoppage_time_seconds: float = 0.0,
) -> WorldState:
    return WorldState(
        match_id="m_rules",
        tick=20,
        simulation_time_seconds=1.0,
        clock=MatchClockState(
            period=period,
            period_elapsed_seconds=1.0,
            total_elapsed_seconds=1.0,
            nominal_half_seconds=nominal_half_seconds,
            stoppage_time_seconds=stoppage_time_seconds,
        ),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        home_attacks_positive_x=home_attacks_positive_x,
        ball=ball,
        players=(
            PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=2.0, y=34.0),
            PlayerState(
                player_id="home_9",
                team_id="home",
                role=PlayerRole.ST,
                x=90.0,
                y=34.0,
                action_state=ActionLifecycleState(
                    action_id="pending_1",
                    phase=ActionPhase.PREPARING,
                    phase_ticks_remaining=1,
                    action=MoveAction(direction=0.0, intensity=1.0),
                ),
            ),
            PlayerState(player_id="away_gk", team_id="away", role=PlayerRole.GK, x=103.0, y=34.0),
            PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=60.0, y=34.0),
        ),
    )


def test_goal_detection_fast_shots_grazes_and_single_stoppage_event() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    prev_ball = BallState(
        x=103.5, y=34.0, height=1.0, vx=40.0, possession_state=BallPossessionState.IN_FLIGHT,
        last_touch_player_id="home_9", last_touch_team_id="home",
    )
    curr_ball = prev_ball.model_copy(update={"x": 105.6})
    world = _live_world_with_ball(curr_ball)

    # Check goal before boundary reset
    goal_res = check_goal_scored(prev_ball, world, pitch, physics)
    assert goal_res.goal_scored is True
    assert goal_res.scoring_team_id == "home"
    assert goal_res.world.home_score == 1
    assert goal_res.world.away_score == 0
    assert goal_res.world.play_phase == MatchPlayPhase.STOPPAGE
    assert goal_res.world.restart is not None
    assert goal_res.world.restart.restart_type == RestartType.KICK_OFF
    assert goal_res.world.restart.team_id == "away"
    assert goal_res.world.ball.possession_state == BallPossessionState.DEAD
    assert all(not p.action_state.is_busy for p in goal_res.world.players)
    assert len(goal_res.events) == 1
    assert goal_res.events[0].event_type == MatchEventType.GOAL

    # Boundary check and repeat goal check emit nothing once stopped
    bnd_after = check_pitch_boundaries(prev_ball, goal_res.world, pitch, physics)
    assert bnd_after.exited is False
    assert bnd_after.events == ()
    repeat_goal = check_goal_scored(prev_ball, goal_res.world, pitch, physics)
    assert repeat_goal.goal_scored is False
    assert repeat_goal.events == ()

    # Partial crossing (< 105.11) is not a goal
    partial = _live_world_with_ball(prev_ball.model_copy(update={"x": 105.10}))
    assert check_goal_scored(prev_ball, partial, pitch, physics).goal_scored is False

    # Post graze (30.34 + 0.11 = 30.45) is not a goal; 30.46 is inside
    prev_graze = prev_ball.model_copy(update={"y": 30.45})
    post_graze = _live_world_with_ball(prev_graze.model_copy(update={"x": 105.2}))
    assert check_goal_scored(prev_graze, post_graze, pitch, physics).goal_scored is False
    prev_inside = prev_ball.model_copy(update={"y": 30.46})
    inside_post = _live_world_with_ball(prev_inside.model_copy(update={"x": 105.2}))
    assert check_goal_scored(prev_inside, inside_post, pitch, physics).goal_scored is True

    # Crossbar graze (2.44 - 0.11 = 2.33) is not a goal
    prev_bar = prev_ball.model_copy(update={"height": 2.33})
    bar_graze = _live_world_with_ball(prev_bar.model_copy(update={"x": 105.2}))
    assert check_goal_scored(prev_bar, bar_graze, pitch, physics).goal_scored is False

    # Second half swaps ends: West goal scores for Home
    prev_west = prev_ball.model_copy(update={"x": 1.0, "vx": -30.0})
    curr_west = prev_west.model_copy(update={"x": -0.2})
    world_2h = _live_world_with_ball(
        curr_west, period=MatchPeriod.SECOND_HALF, home_attacks_positive_x=False
    )
    res_2h = check_goal_scored(prev_west, world_2h, pitch, physics)
    assert res_2h.goal_scored is True
    assert res_2h.scoring_team_id == "home"


def test_pitch_boundary_throw_in_goal_kick_and_corner_kick() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()

    # Touchline exit -> throw-in to opposing team
    prev_touch = BallState(
        x=40.0, y=0.5, vy=-20.0, possession_state=BallPossessionState.IN_FLIGHT,
        last_touch_player_id="home_9", last_touch_team_id="home",
    )
    curr_touch = prev_touch.model_copy(update={"x": 42.0, "y": -0.2})
    res_throw = check_pitch_boundaries(
        prev_touch, _live_world_with_ball(curr_touch), pitch, physics
    )
    assert res_throw.exited is True
    assert res_throw.events[0].event_type == MatchEventType.THROW_IN
    assert res_throw.world.restart is not None
    assert res_throw.world.restart.team_id == "away"
    assert res_throw.world.restart.spot.y == 0.0

    # East goal-line wide exit touched last by attacker -> goal kick to defending GK
    prev_gk = BallState(
        x=104.0, y=20.0, vx=25.0, possession_state=BallPossessionState.IN_FLIGHT,
        last_touch_player_id="home_9", last_touch_team_id="home",
    )
    curr_gk = prev_gk.model_copy(update={"x": 105.3})
    res_gk = check_pitch_boundaries(
        prev_gk, _live_world_with_ball(curr_gk), pitch, physics
    )
    assert res_gk.events[0].event_type == MatchEventType.GOAL_KICK
    assert res_gk.world.restart is not None
    assert res_gk.world.restart.team_id == "away"
    assert res_gk.world.restart.taker_id == "away_gk"
    assert res_gk.world.restart.spot == Position2D(x=99.5, y=34.0)

    # East goal-line exit touched last by defender -> corner kick to attacking team
    prev_cor = prev_gk.model_copy(
        update={"y": 50.0, "last_touch_player_id": "away_gk", "last_touch_team_id": "away"}
    )
    curr_cor = prev_cor.model_copy(update={"x": 105.3})
    res_cor = check_pitch_boundaries(
        prev_cor, _live_world_with_ball(curr_cor), pitch, physics
    )
    assert res_cor.events[0].event_type == MatchEventType.CORNER_KICK
    assert res_cor.world.restart is not None
    assert res_cor.world.restart.team_id == "home"
    assert res_cor.world.restart.spot == Position2D(x=105.0, y=68.0)

    # Activate stoppage -> RESTART and confirm duplicate boundary call emits 0 events
    assert check_pitch_boundaries(prev_cor, res_cor.world, pitch, physics).events == ()
    active = activate_pending_restart(res_cor.world, place_taker=True)
    assert active.play_phase == MatchPlayPhase.RESTART
    assert active.get_player("home_9").position == Position2D(x=105.0, y=68.0)  # type: ignore[union-attr]


def test_match_clock_stoppage_time_half_time_and_terminal_full_time() -> None:
    pitch = Pitch()
    timing = TimingConfig(tick_rate_hz=20, simulation_seconds_per_match_second=0.05)
    # Each 0.05s tick advances match clock by 1.0 match second
    world = _live_world_with_ball(
        BallState(x=50.0, y=34.0, possession_state=BallPossessionState.FREE),
        period=MatchPeriod.FIRST_HALF,
        nominal_half_seconds=3.0,
        stoppage_time_seconds=1.0,
    ).model_copy(
        update={
            "clock": MatchClockState(
                period=MatchPeriod.FIRST_HALF,
                period_elapsed_seconds=2.5,
                total_elapsed_seconds=2.5,
                nominal_half_seconds=3.0,
                stoppage_time_seconds=1.0,
            )
        }
    )

    # Tick -> 3.5s enters stoppage time (3.0 <= 3.5 < 4.0)
    r1 = update_match_clock(world, timing, pitch)
    assert r1.world.clock.period == MatchPeriod.FIRST_HALF
    assert r1.world.clock.is_stoppage_time is True
    assert r1.events == ()

    # Pending corner restart at 3.5s gets overridden by period end at 4.5s
    with_pending_corner = r1.world.model_copy(
        update={
            "play_phase": MatchPlayPhase.RESTART,
            "ball": BallState(x=105.0, y=68.0, possession_state=BallPossessionState.DEAD),
            "restart": RestartState(
                restart_type=RestartType.CORNER_KICK,
                team_id="home",
                spot=Position2D(x=105.0, y=68.0),
            ),
        }
    )
    r2 = update_match_clock(with_pending_corner, timing, pitch)
    assert r2.world.clock.period == MatchPeriod.HALF_TIME
    assert r2.world.home_attacks_positive_x is False
    assert r2.world.restart is not None
    assert r2.world.restart.restart_type == RestartType.KICK_OFF
    assert r2.events[0].event_type == MatchEventType.PERIOD_END

    # Start second half -> SECOND_HALF KICK_OFF
    r_2h = start_second_half(r2.world, pitch, taker_id="away_9")
    assert r_2h.world.clock.period == MatchPeriod.SECOND_HALF
    assert r_2h.world.play_phase == MatchPlayPhase.KICK_OFF
    assert r_2h.events[0].event_type == MatchEventType.PERIOD_START

    # Advance to full time -> terminal
    near_ft = r_2h.world.model_copy(
        update={
            "clock": r_2h.world.clock.model_copy(
                update={"period_elapsed_seconds": 2.5, "nominal_half_seconds": 3.0}
            )
        }
    )
    r_ft = update_match_clock(near_ft, timing, pitch)
    assert r_ft.world.clock.period == MatchPeriod.FULL_TIME
    assert r_ft.world.play_phase == MatchPlayPhase.FULL_TIME
    assert r_ft.world.restart is None
    assert r_ft.events[0].event_type == MatchEventType.PERIOD_END
    assert WorldState.model_validate(r_ft.world.model_dump()) == r_ft.world

    # Terminal full-time never changes again
    after_ft = update_match_clock(r_ft.world, timing, pitch)
    assert after_ft.world == r_ft.world
    assert after_ft.events == ()
