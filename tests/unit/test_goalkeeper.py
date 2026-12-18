"""Unit tests for goalkeeper saves, dive recovery, distribution, and SimpleGoalkeeperPolicy."""

from agents.policies import SimpleGoalkeeperPolicy
from simulation.actions import (
    GoalkeeperAction,
    GoalkeeperActionKind,
    resolve_actions,
    validate_actions,
)
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import SimulationConfig
from simulation.coordinates import Position2D
from simulation.events import EventOutcome, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


def _gk_world(ball: BallState, gk_x: float = 2.5, gk_y: float = 34.0) -> tuple[WorldState, Pitch, SimulationConfig]:
    pitch = Pitch()
    config = SimulationConfig()
    players = (
        PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=gk_x, y=gk_y),
        PlayerState(player_id="home_3", team_id="home", role=PlayerRole.CB, x=22.0, y=50.0),
        PlayerState(player_id="home_7", team_id="home", role=PlayerRole.RW, x=35.0, y=15.0),
        PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=24.0, y=50.0),
    )
    world = WorldState(
        match_id="m_gk",
        tick=30,
        simulation_time_seconds=1.5,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=1.5),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        ball=ball,
        players=players,
    )
    return world, pitch, config


def test_goalkeeper_catch_parry_dive_recovery_and_box_validation() -> None:
    # Moderate shot caught cleanly
    shot_catch = BallState(
        x=4.5, y=34.0, height=1.2, vx=-20.0, possession_state=BallPossessionState.IN_FLIGHT
    )
    world, pitch, config = _gk_world(shot_catch)
    catch_action = GoalkeeperAction(kind=GoalkeeperActionKind.CATCH)
    val = validate_actions({"home_gk": catch_action}, world, pitch, config.physics)
    assert "home_gk" in val.accepted_actions
    res = resolve_actions(val.accepted_actions, world, config, pitch)
    assert res.world.ball.possession_state == BallPossessionState.CONTROLLED
    assert res.world.ball.owner_id == "home_gk"
    assert res.events[0].event_type == MatchEventType.SAVE
    assert res.events[0].outcome == EventOutcome.SAVED
    assert res.events[0].metadata["caught"] is True

    # Fast rocket shot (>24 m/s) parried into FREE and triggers dive recovery
    rocket = BallState(
        x=4.8, y=35.0, height=1.0, vx=-30.0, possession_state=BallPossessionState.IN_FLIGHT
    )
    world_fast, _, _ = _gk_world(rocket)
    res_parry = resolve_actions(
        {"home_gk": GoalkeeperAction(kind=GoalkeeperActionKind.CATCH)},
        world_fast,
        config,
        pitch,
    )
    assert res_parry.world.ball.possession_state == BallPossessionState.FREE
    assert res_parry.world.ball.owner_id is None
    assert res_parry.world.ball.last_touch_player_id == "home_gk"
    assert res_parry.events[0].event_type == MatchEventType.SAVE
    assert res_parry.events[0].metadata["caught"] is False
    gk_diving = res_parry.world.get_player("home_gk")
    assert gk_diving is not None and gk_diving.goalkeeper_state is not None
    assert gk_diving.goalkeeper_state.is_diving is True
    assert gk_diving.goalkeeper_state.dive_ticks_remaining == config.physics.goalkeeper_dive_recovery_ticks

    # Cannot handle again while diving; ticks recover back to ready
    busy_val = validate_actions({"home_gk": catch_action}, res_parry.world, pitch, config.physics)
    assert busy_val.rejected_events[0].reason == "goalkeeper_diving_recovery"
    curr = res_parry.world
    for step in range(config.physics.goalkeeper_dive_recovery_ticks):
        curr = resolve_actions({}, curr.model_copy(update={"tick": 31 + step}), config, pitch).world
    gk_ready = curr.get_player("home_gk")
    assert gk_ready is not None and gk_ready.goalkeeper_state is not None
    assert gk_ready.goalkeeper_state.is_diving is False

    # Outside penalty area cannot catch/parry
    outside_world, _, _ = _gk_world(shot_catch, gk_x=25.0)
    out_val = validate_actions({"home_gk": catch_action}, outside_world, pitch, config.physics)
    assert out_val.rejected_events[0].reason == "goalkeeper_outside_penalty_area"


def test_simple_goalkeeper_policy_positioning_sweeper_and_saves() -> None:
    policy = SimpleGoalkeeperPolicy()
    ball_wing = BallState(x=30.0, y=60.0, possession_state=BallPossessionState.FREE)
    world, pitch, config = _gk_world(ball_wing)
    gk = world.get_player("home_gk")
    assert gk is not None

    pos_act = policy.decide(gk, world, pitch, config.physics)
    assert isinstance(pos_act, GoalkeeperAction)
    assert pos_act.kind == GoalkeeperActionKind.POSITIONING
    assert pos_act.target_position is not None
    assert pitch.west_goal_area.contains(pos_act.target_position)
    assert pos_act.target_position.y > 34.0

    # Sweeper-keeper claims loose ball inside box when unchallenged
    loose_box = BallState(x=10.0, y=34.0, possession_state=BallPossessionState.FREE)
    world_sweep, _, _ = _gk_world(loose_box, gk_x=4.0)
    gk_sweep = world_sweep.get_player("home_gk")
    assert gk_sweep is not None
    sweep_act = policy.decide(gk_sweep, world_sweep, pitch, config.physics)
    assert isinstance(sweep_act, GoalkeeperAction)
    assert sweep_act.kind == GoalkeeperActionKind.POSITIONING
    assert sweep_act.target_position == Position2D(x=10.0, y=34.0)

    # Moderate shot on target -> CATCH; fast shot -> PARRY wide
    mod_shot = BallState(
        x=5.0, y=34.0, vx=-18.0, possession_state=BallPossessionState.IN_FLIGHT
    )
    world_mod, _, _ = _gk_world(mod_shot)
    act_mod = policy.decide(world_mod.get_player("home_gk"), world_mod, pitch, config.physics)  # type: ignore[arg-type]
    assert isinstance(act_mod, GoalkeeperAction) and act_mod.kind == GoalkeeperActionKind.CATCH

    fast_shot = BallState(
        x=5.0, y=35.0, vx=-30.0, possession_state=BallPossessionState.IN_FLIGHT
    )
    world_fast, _, _ = _gk_world(fast_shot)
    act_fast = policy.decide(world_fast.get_player("home_gk"), world_fast, pitch, config.physics)  # type: ignore[arg-type]
    assert isinstance(act_fast, GoalkeeperAction) and act_fast.kind == GoalkeeperActionKind.PARRY
    assert act_fast.direction is not None


def test_simple_goalkeeper_distribution_and_goal_kick() -> None:
    policy = SimpleGoalkeeperPolicy()
    held_ball = BallState(
        x=3.0,
        y=34.0,
        possession_state=BallPossessionState.CONTROLLED,
        owner_id="home_gk",
        last_touch_player_id="home_gk",
        last_touch_team_id="home",
    )
    world, pitch, config = _gk_world(held_ball)
    gk = world.get_player("home_gk")
    assert gk is not None

    dist_act = policy.decide(gk, world, pitch, config.physics)
    assert isinstance(dist_act, GoalkeeperAction)
    assert dist_act.kind == GoalkeeperActionKind.DISTRIBUTION
    # home_3 at (22, 50) is closely marked by away_9 at (24, 50); home_7 at (35, 15) is open
    assert dist_act.target_position == Position2D(x=35.0, y=15.0)

    val = validate_actions({"home_gk": dist_act}, world, pitch, config.physics)
    assert "home_gk" in val.accepted_actions
    res = resolve_actions(val.accepted_actions, world, config, pitch)
    assert res.world.ball.possession_state == BallPossessionState.IN_FLIGHT
    assert res.world.ball.vx > 0.0
    assert res.events[0].event_type == MatchEventType.PASS

    # Goal kick restart handled by SimpleGoalkeeperPolicy
    gk_restart = world.model_copy(
        update={
            "play_phase": MatchPlayPhase.RESTART,
            "restart": RestartState(
                restart_type=RestartType.GOAL_KICK,
                team_id="home",
                spot=Position2D(x=5.5, y=34.0),
                taker_id="home_gk",
            ),
            "ball": BallState(x=5.5, y=34.0, possession_state=BallPossessionState.DEAD),
            "players": (
                gk.model_copy(update={"x": 5.5, "y": 34.0}),
                *world.players[1:],
            ),
        }
    )
    gk_res_act = policy.decide(gk_restart.get_player("home_gk"), gk_restart, pitch, config.physics)  # type: ignore[arg-type]
    val_gk = validate_actions({"home_gk": gk_res_act}, gk_restart, pitch, config.physics)
    res_gk = resolve_actions(val_gk.accepted_actions, gk_restart, config, pitch)
    assert res_gk.world.play_phase == MatchPlayPhase.LIVE
    assert res_gk.world.ball.possession_state == BallPossessionState.IN_FLIGHT
