"""Unit tests for action validation, lifecycle ticks, pass/shot execution, and restarts."""

import math

import pytest

from simulation.actions import (
    ActionLifecycleState,
    ActionPhase,
    DribbleAction,
    GoalkeeperAction,
    GoalkeeperActionKind,
    HoldAction,
    MoveAction,
    PassAction,
    PassType,
    PressAction,
    ShootAction,
    ShotType,
    clear_pending_actions,
    compute_pass_velocity,
    compute_shot_velocity,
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


def _live_world(owner_x: float = 50.0, owner_y: float = 34.0) -> tuple[WorldState, Pitch, SimulationConfig]:
    pitch = Pitch()
    config = SimulationConfig()
    players = (
        PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=3.0, y=34.0),
        PlayerState(player_id="home_9", team_id="home", role=PlayerRole.ST, x=owner_x, y=owner_y),
        PlayerState(player_id="home_7", team_id="home", role=PlayerRole.RW, x=65.0, y=20.0),
        PlayerState(player_id="away_4", team_id="away", role=PlayerRole.CB, x=75.0, y=34.0),
    )
    world = WorldState(
        match_id="m_1",
        tick=10,
        simulation_time_seconds=0.5,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=0.5),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        ball=BallState(
            x=owner_x + 0.4,
            y=owner_y,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="home_9",
            last_touch_player_id="home_9",
            last_touch_team_id="home",
        ),
        players=players,
    )
    return world, pitch, config


def test_action_validation_rejections_with_logged_reasons() -> None:
    world, pitch, config = _live_world()
    busy_home7 = world.players[2].model_copy(
        update={
            "action_state": ActionLifecycleState(
                action_id="old",
                phase=ActionPhase.RECOVERING,
                phase_ticks_remaining=1,
                kick_applied=True,
                action=MoveAction(direction=0.0, intensity=0.5),
            )
        }
    )
    world = world.model_copy(update={"players": (world.players[0], world.players[1], busy_home7, world.players[3])})

    res = validate_actions(
        {
            "home_gk": ShootAction(direction=0.0, power=0.8),
            "home_7": MoveAction(direction=0.0, intensity=0.5),
            "away_4": PassAction(target_position=Position2D(x=60.0, y=34.0), power=0.5),
            "home_9": GoalkeeperAction(kind=GoalkeeperActionKind.CATCH),
            "missing": MoveAction(direction=0.0, intensity=0.5),
        },
        world,
        pitch,
        config.physics,
    )
    assert res.accepted_actions == {}
    reasons = {evt.player_id or "missing": evt.reason for evt in res.rejected_events}
    assert reasons == {
        "home_gk": "action_not_allowed_for_role",
        "home_7": "player_busy_in_action",
        "away_4": "requires_ball_possession",
        "home_9": "action_not_allowed_for_role",
        "missing": "unknown_player",
    }

    bad_target = validate_actions(
        {"home_9": PassAction(target_position=Position2D(x=110.0, y=34.0), power=0.5)},
        world,
        pitch,
        config.physics,
    )
    assert bad_target.rejected_events[0].reason == "target_out_of_pitch"

    bad_teammate = validate_actions(
        {
            "home_9": PassAction(
                target_position=Position2D(x=75.0, y=34.0),
                target_player_id="away_4",
                power=0.5,
            )
        },
        world,
        pitch,
        config.physics,
    )
    assert bad_teammate.rejected_events[0].reason == "invalid_pass_target_player"


def test_pass_lifecycle_prep_exec_recovery_and_pass_variants() -> None:
    world, pitch, config = _live_world()
    pass_action = PassAction(
        target_position=Position2D(x=65.0, y=20.0),
        target_player_id="home_7",
        pass_type=PassType.GROUND,
        power=0.5,
    )

    # Tick 10: preparation_ticks=1 -> enters PREPARING, no kick yet
    val0 = validate_actions({"home_9": pass_action}, world, pitch, config.physics)
    res0 = resolve_actions(val0.accepted_actions, world, config, pitch)
    p9_0 = res0.world.get_player("home_9")
    assert p9_0 is not None
    assert p9_0.action_state.phase == ActionPhase.EXECUTING
    assert p9_0.action_state.kick_applied is False
    assert res0.world.ball.possession_state == BallPossessionState.CONTROLLED
    assert res0.events == ()

    # Tick 11: executes ONCE, enters RECOVERING(2)
    world1 = res0.world.model_copy(update={"tick": 11, "simulation_time_seconds": 0.55})
    res1 = resolve_actions({}, world1, config, pitch)
    p9_1 = res1.world.get_player("home_9")
    assert p9_1 is not None
    assert p9_1.action_state.phase == ActionPhase.RECOVERING
    assert p9_1.action_state.phase_ticks_remaining == 2
    assert p9_1.action_state.kick_applied is True
    assert res1.world.ball.possession_state == BallPossessionState.IN_FLIGHT
    assert res1.world.ball.owner_id is None
    assert res1.world.ball.last_touch_player_id == "home_9"
    assert res1.world.ball.action_origin is not None
    assert len(res1.events) == 1
    assert res1.events[0].event_type == MatchEventType.PASS

    # Tick 12 & 13: recovers without kicking again, then returns to IDLE
    world2 = res1.world.model_copy(update={"tick": 12, "simulation_time_seconds": 0.60})
    res2 = resolve_actions({}, world2, config, pitch)
    assert res2.world.get_player("home_9").action_state.phase == ActionPhase.RECOVERING  # type: ignore[union-attr]
    assert res2.events == ()

    world3 = res2.world.model_copy(update={"tick": 13, "simulation_time_seconds": 0.65})
    res3 = resolve_actions({}, world3, config, pitch)
    assert res3.world.get_player("home_9").action_state.phase == ActionPhase.IDLE  # type: ignore[union-attr]

    # Compare ground vs through vs lofted velocities
    gx, gy, gz = compute_pass_velocity(Position2D(x=50.0, y=34.0), pass_action, config.physics)
    through = pass_action.model_copy(update={"pass_type": PassType.THROUGH})
    tx, ty, tz = compute_pass_velocity(Position2D(x=50.0, y=34.0), through, config.physics)
    lofted = pass_action.model_copy(update={"pass_type": PassType.LOFTED})
    lx, ly, lz = compute_pass_velocity(Position2D(x=50.0, y=34.0), lofted, config.physics)
    assert gz == 0.0 and tz == 0.0
    assert math.hypot(tx, ty) > math.hypot(gx, gy)
    assert lz > 0.0


def test_voluntary_cancel_during_prep_and_eligibility_recheck() -> None:
    world, pitch, config = _live_world()
    # Shoot has preparation_ticks=2
    shoot = ShootAction(direction=0.0, power=0.9)
    res0 = resolve_actions({"home_9": shoot}, world, config, pitch)
    p9 = res0.world.get_player("home_9")
    assert p9 is not None and p9.action_state.phase == ActionPhase.PREPARING

    # Cancel during PREPARING and switch to PassAction
    pass_action = PassAction(target_position=Position2D(x=65.0, y=20.0), power=0.4)
    val1 = validate_actions({"home_9": pass_action}, res0.world, pitch, config.physics)
    assert "home_9" in val1.accepted_actions
    res1 = resolve_actions(val1.accepted_actions, res0.world.model_copy(update={"tick": 11}), config, pitch)
    assert res1.world.get_player("home_9").action_state.action == pass_action  # type: ignore[union-attr]

    # Lose possession before execution tick -> rejected on execution recheck, no kick
    lost_world = res1.world.model_copy(
        update={
            "tick": 12,
            "ball": res1.world.ball.model_copy(
                update={"possession_state": BallPossessionState.FREE, "owner_id": None}
            ),
        }
    )
    res2 = resolve_actions({}, lost_world, config, pitch)
    assert res2.world.get_player("home_9").action_state.phase == ActionPhase.IDLE  # type: ignore[union-attr]
    assert len(res2.events) == 1
    assert res2.events[0].event_type == MatchEventType.ACTION_REJECTED
    assert res2.events[0].outcome == EventOutcome.REJECTED
    assert res2.events[0].reason == "requires_ball_possession"


def test_shot_variants_kickoff_resumption_and_stoppage_clearing() -> None:
    world, pitch, config = _live_world()
    for shot_type in (ShotType.STANDARD, ShotType.FINESSE, ShotType.VOLLEY, ShotType.HEADER):
        vx, vy, vz = compute_shot_velocity(
            ShootAction(direction=0.0, power=0.8, shot_type=shot_type),
            config.physics,
        )
        assert vx > 0.0 and vy == pytest.approx(0.0) and vz > 0.0

    # Kick-off resumption by designated taker
    kickoff_world = WorldState(
        match_id="m_ko",
        tick=0,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF),
        play_phase=MatchPlayPhase.KICK_OFF,
        restart=RestartState(
            restart_type=RestartType.KICK_OFF,
            team_id="home",
            spot=Position2D(x=52.5, y=34.0),
            taker_id="home_9",
        ),
        home_team_id="home",
        away_team_id="away",
        ball=BallState(x=52.5, y=34.0, possession_state=BallPossessionState.DEAD),
        players=(
            PlayerState(player_id="home_9", team_id="home", role=PlayerRole.ST, x=52.3, y=34.0),
            PlayerState(player_id="home_7", team_id="home", role=PlayerRole.RW, x=45.0, y=20.0),
            PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=63.0, y=34.0),
        ),
    )
    kickoff_pass = PassAction(target_position=Position2D(x=45.0, y=20.0), power=0.3)
    # Wrong taker rejected
    bad_ko = validate_actions({"home_7": kickoff_pass}, kickoff_world, pitch, config.physics)
    assert bad_ko.rejected_events[0].reason == "not_designated_restart_taker"

    # Correct taker prepares at tick 0, kicks at tick 1 -> LIVE
    val_ko = validate_actions({"home_9": kickoff_pass}, kickoff_world, pitch, config.physics)
    res_ko0 = resolve_actions(val_ko.accepted_actions, kickoff_world, config, pitch)
    res_ko1 = resolve_actions(
        {}, res_ko0.world.model_copy(update={"tick": 1, "simulation_time_seconds": 0.05}), config, pitch
    )
    validated_live = WorldState.model_validate(res_ko1.world.model_dump())
    assert validated_live.play_phase == MatchPlayPhase.LIVE
    assert validated_live.restart is None
    assert validated_live.ball.possession_state == BallPossessionState.IN_FLIGHT
    assert [e.event_type for e in res_ko1.events] == [
        MatchEventType.KICK_OFF,
        MatchEventType.PASS,
    ]

    # Stoppage clears pending actions
    stopped = kickoff_world.model_copy(
        update={
            "play_phase": MatchPlayPhase.STOPPAGE,
            "restart": RestartState(
                restart_type=RestartType.THROW_IN,
                team_id="away",
                spot=Position2D(x=40.0, y=0.0),
            ),
            "players": res_ko0.world.players,
        }
    )
    cleared_res = resolve_actions({}, stopped, config, pitch)
    assert all(not p.action_state.is_busy for p in cleared_res.world.players)
    assert all(not p.action_state.is_busy for p in clear_pending_actions(res_ko0.world.players))


def test_dribble_hold_and_press_produce_expected_movement_commands() -> None:
    world, pitch, config = _live_world()
    res = resolve_actions(
        {
            "home_9": DribbleAction(direction=0.0, intensity=1.0),
            "away_4": PressAction(target_player_id="home_9"),
            "home_7": HoldAction(facing_direction=math.pi),
        },
        world,
        config,
        pitch,
    )
    assert res.movement_commands["home_9"].intensity == pytest.approx(
        config.physics.dribble_speed_factor
    )
    assert res.movement_commands["away_4"].direction == pytest.approx(math.pi)
    assert res.movement_commands["away_4"].intensity == pytest.approx(1.0)
    assert "home_7" not in res.movement_commands or res.movement_commands["home_7"].intensity == 0.0
