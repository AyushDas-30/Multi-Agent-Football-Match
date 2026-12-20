"""Unit and integration tests for Steps 67-69 (v2.1 gameplay, ball physics, GK & defense)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agents.memory import AgentMemory
from agents.observations import ObservationConfig, build_agent_observation
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from agents.policies.rule_based import RuleBasedPolicy
from player_model.features.per90 import compute_player_feature_row
from player_model.ingestion.schemas import (
    DataProvenance,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.profiles.schemas import PlayerProfile, ProfileDataQuality
from simulation.actions.schemas import (
    ActionType,
    DribbleAction,
    GoalkeeperAction,
    GoalkeeperActionKind,
    HoldAction,
    InterceptAction,
)
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import (
    PHYSICS_VERSION_V1,
    PHYSICS_VERSION_V2,
    PHYSICS_VERSION_V2_1,
    SimulationConfig,
    make_simulation_config_for_version,
)
from simulation.coordinates import Position2D
from simulation.engine import SimulationEngine
from simulation.physics.ball import step_ball_physics_substepped
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import load_replay
from simulation.run_match import run_headless_match
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import BuildUpStyle, TeamInstruction
from tactics.roles import assign_team_role_instructions


def _gk_profile(pid: str, pace: float, awareness: float, passing: float) -> PlayerProfile:
    prov = DataProvenance(
        provider="unit_test",
        source_url_or_id="step69",
        retrieval_date="2026-12-20",
        competition="Test",
        season="2026/2027",
        data_version="1.0",
        license_reference="test",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id=pid,
        team_id="home",
        competition="Test",
        season="2026/2027",
        minutes_played=900.0,
        appearances=10,
        starts=10,
    )
    ident = PlayerIdentityRecord(
        player_id=pid,
        player_name=pid,
        team_id="home",
        team_name="Home FC",
        competition="Test",
        season="2026/2027",
        primary_position="GK",
        canonical_role=PlayerRole.GK,
    )
    return PlayerProfile(
        player_id=pid,
        player_name=pid,
        team_id="home",
        team_name="Home FC",
        season="2026/2027",
        competition="Test",
        position="GK",
        canonical_role=PlayerRole.GK,
        primary_position="GK",
        minutes_played=900.0,
        raw_statistics=raw,
        feature_row=compute_player_feature_row(ident, raw),
        technical={"passing": passing},
        defensive={"defensive_awareness": awareness},
        physical={"pace": pace},
        data_quality=ProfileDataQuality(
            sample_confidence=0.67,
            minutes_played=900.0,
            smoothing_k_minutes=450.0,
            is_synthetic_test_fixture=True,
        ),
        source_references=prov,
    )


def _world(
    players: tuple[PlayerState, ...],
    ball: BallState,
    *,
    phase: MatchPlayPhase = MatchPlayPhase.LIVE,
    restart: RestartState | None = None,
) -> WorldState:
    return WorldState(
        match_id="s67_69",
        tick=20,
        simulation_time_seconds=1.0,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=1.0),
        play_phase=phase,
        home_team_id="home",
        away_team_id="away",
        ball=ball,
        players=players,
        restart=restart,
    )


def test_v2_1_config_preserves_legacy_defaults() -> None:
    v1 = SimulationConfig()
    v2 = make_simulation_config_for_version(PHYSICS_VERSION_V2)
    v2_1 = make_simulation_config_for_version(PHYSICS_VERSION_V2_1)
    assert v1.physics_config_version == PHYSICS_VERSION_V1
    assert v1.action_timings[ActionType.INTERCEPT].recovery_ticks == 1
    assert v2.action_timings[ActionType.INTERCEPT].recovery_ticks == 1
    assert v2.physics.ball_air_drag_quadratic_per_m == 0.0
    assert v2.physics.settle_in_flight_ball_to_free is False
    assert v2_1.physics_config_version == PHYSICS_VERSION_V2_1
    assert v2_1.action_timings[ActionType.INTERCEPT].recovery_ticks == 0
    assert v2_1.physics.ball_air_drag_quadratic_per_m == pytest.approx(0.010)
    assert v2_1.physics.ball_bounce_horizontal_damping == pytest.approx(0.85)
    assert v2_1.physics.settle_in_flight_ball_to_free is True
    assert v2_1.physics.auto_cancel_chase_on_possession is True


def test_step68_calibrated_lofted_trajectories_and_ground_settling() -> None:
    v2 = make_simulation_config_for_version(PHYSICS_VERSION_V2).physics
    v2_1 = make_simulation_config_for_version(PHYSICS_VERSION_V2_1).physics

    def _run(vx: float, vz: float, phys):
        ball = BallState(
            x=0.0, y=34.0, height=0.0, vx=vx, vy=0.0, vz=vz, possession_state=BallPossessionState.IN_FLIGHT
        )
        bounces = 0
        was_air = vz > 0.0
        for _ in range(240):
            prev_vz = ball.vz
            ball = step_ball_physics_substepped(ball, phys, 0.05, substeps=phys.ball_substeps)
            if was_air and prev_vz < 0.0 and ball.vz > 0.0:
                bounces += 1
            was_air = ball.height > 0.0 or ball.vz > 0.0
            if not was_air and ball.ground_speed_mps <= 1e-4:
                break
        return ball, bounces

    v2_pass, v2_b = _run(22.0, 6.0, v2)
    v21_pass, v21_b = _run(22.0, 6.0, v2_1)
    assert v2_pass.x > 120.0 and v2_pass.possession_state == BallPossessionState.IN_FLIGHT
    assert 35.0 <= v21_pass.x <= 60.0 and v21_b <= 3
    assert v21_pass.possession_state == BallPossessionState.FREE
    assert v2_b > v21_b

    v21_shot, v21_sb = _run(30.0, 4.5, v2_1)
    assert 40.0 <= v21_shot.x <= 70.0 and v21_sb <= 3
    assert v21_shot.possession_state == BallPossessionState.FREE


def test_step67_intercept_runs_continuously_and_auto_cancels_on_possession() -> None:
    pitch = Pitch()
    cfg_v2_1 = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=67)
    players = (
        PlayerState(player_id="home_09", team_id="home", role=PlayerRole.ST, x=40.0, y=34.0),
        PlayerState(player_id="away_09", team_id="away", role=PlayerRole.ST, x=90.0, y=34.0),
    )
    ball = BallState(x=50.0, y=34.0, possession_state=BallPossessionState.FREE)
    world = _world(players, ball)

    from simulation.actions.execution import resolve_actions

    curr = world
    for tick_offset in range(10):
        res = resolve_actions(
            {"home_09": InterceptAction(target_position=Position2D(x=50.0, y=34.0))},
            curr.model_copy(update={"tick": 20 + tick_offset}),
            cfg_v2_1,
            pitch,
        )
        curr = res.world
        # Manual movement integration on velocity check
        p = curr.get_player("home_09")
        assert p is not None and not p.action_state.is_busy
        assert "home_09" in res.movement_commands

    # Kickoff taker turns toward own half when teammates are behind its forward sight cone
    pol = RuleBasedPolicy(pitch, cfg_v2_1.physics)
    ko_taker = PlayerState(player_id="home_09", team_id="home", role=PlayerRole.ST, x=52.5, y=34.0, facing_angle=0.0)
    ko_mate = PlayerState(player_id="home_08", team_id="home", role=PlayerRole.CM, x=44.0, y=34.0)
    ko_world = _world(
        (ko_taker, ko_mate),
        BallState(x=52.5, y=34.0, possession_state=BallPossessionState.DEAD),
        phase=MatchPlayPhase.KICK_OFF,
        restart=RestartState(
            restart_type=RestartType.KICK_OFF,
            team_id="home",
            spot=Position2D(x=52.5, y=34.0),
            taker_id="home_09",
        ),
    )
    obs = build_agent_observation(ko_taker, ko_world, AgentMemory(), pitch, ObservationConfig())
    ko_action = pol.select_action(obs, TeamInstruction(), AgentMemory())
    assert isinstance(ko_action, HoldAction)
    assert ko_action.facing_direction == pytest.approx(math.pi)

    # Open unpressured ball carrier dribbles forward instead of forcing an immediate backward pass
    carrier = PlayerState(player_id="home_08", team_id="home", role=PlayerRole.CM, x=45.0, y=34.0, facing_angle=0.0)
    back_mate = PlayerState(player_id="home_04", team_id="home", role=PlayerRole.CB, x=35.0, y=34.0)
    far_opp = PlayerState(player_id="away_09", team_id="away", role=PlayerRole.ST, x=80.0, y=34.0)
    open_w = _world(
        (carrier, back_mate, far_opp),
        BallState(x=45.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_08"),
    )
    open_obs = build_agent_observation(carrier, open_w, AgentMemory(), pitch, ObservationConfig(full_information=True))
    open_act = pol.select_action(open_obs, TeamInstruction(), AgentMemory())
    assert isinstance(open_act, DribbleAction)


def test_step67_engine_clears_cached_chase_and_gk_save_on_possession() -> None:
    from agents.base import BasePlayerAgent

    class _FixedAgent(BasePlayerAgent):
        def __init__(self, p: PlayerState, action):
            self.player_id = p.player_id
            self.team_id = p.team_id
            self.role = p.role
            self._action = action

        def observe(self, w):
            return w

        def decide(self, obs, instr):
            return self._action

        def update_memory(self, obs, act, out):
            return None

    pitch = Pitch()
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=7)
    gk = PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=3.0, y=34.0)
    outfield = PlayerState(player_id="away_09", team_id="away", role=PlayerRole.ST, x=80.0, y=34.0)
    world = _world(
        (gk, outfield),
        BallState(x=3.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_gk"),
    )
    agents = [
        _FixedAgent(gk, GoalkeeperAction(kind=GoalkeeperActionKind.CATCH, target_position=Position2D(x=3.45, y=34.0))),
        _FixedAgent(outfield, HoldAction()),
    ]
    engine = SimulationEngine(world, agents, cfg, pitch=pitch)
    engine._continuous_actions["home_gk"] = GoalkeeperAction(
        kind=GoalkeeperActionKind.CATCH, target_position=Position2D(x=3.45, y=34.0)
    )
    act, decided = engine.schedule_or_continue(
        gk,
        world,  # type: ignore[arg-type]
        TeamInstruction(),
        world.model_copy(update={"tick": 21}),  # non-decision tick
    )
    assert decided is False
    assert act is None


def test_step69_goalkeeper_sweeper_1v1_distribution_and_defensive_lines() -> None:
    pitch = Pitch()
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=69)
    obs_cfg = ObservationConfig(full_information=True)
    gk = PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=2.0, y=34.0)
    cb = PlayerState(player_id="home_cb", team_id="home", role=PlayerRole.CB, x=18.0, y=42.0)
    st = PlayerState(player_id="home_st", team_id="home", role=PlayerRole.ST, x=52.0, y=28.0)
    opp = PlayerState(player_id="away_09", team_id="away", role=PlayerRole.ST, x=68.0, y=34.0)

    low_pol = SimpleGoalkeeperPolicy(_gk_profile("home_gk", pace=0.25, awareness=0.25, passing=0.3))
    high_pol = SimpleGoalkeeperPolicy(_gk_profile("home_gk", pace=0.90, awareness=0.90, passing=0.9))

    w_far = _world((gk, cb, st, opp), BallState(x=68.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09"))
    obs_far = build_agent_observation(gk, w_far, AgentMemory(), pitch, obs_cfg)
    low_act = low_pol.decide_from_observation(obs_far, TeamInstruction(defensive_line=0.25), pitch, cfg.physics)
    high_act = high_pol.decide_from_observation(obs_far, TeamInstruction(defensive_line=0.85), pitch, cfg.physics)
    assert isinstance(low_act, GoalkeeperAction) and isinstance(high_act, GoalkeeperAction)
    assert low_act.target_position is not None and high_act.target_position is not None
    assert high_act.target_position.x > low_act.target_position.x + 4.0

    # 1v1 attacker entering box pushes GK off the goal line to narrow the angle
    w_1v1 = _world(
        (gk, cb.model_copy(update={"x": 30.0}), opp.model_copy(update={"x": 15.0, "y": 36.0})),
        BallState(x=15.0, y=36.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09"),
    )
    obs_1v1 = build_agent_observation(gk, w_1v1, AgentMemory(), pitch, obs_cfg)
    act_1v1 = high_pol.decide_from_observation(obs_1v1, TeamInstruction(), pitch, cfg.physics)
    assert isinstance(act_1v1, GoalkeeperAction) and act_1v1.target_position is not None
    assert act_1v1.target_position.x > 3.5

    # SHORT vs DIRECT build-up distribution targets closer vs farther open teammate
    w_dist = _world(
        (gk, cb, st, opp.model_copy(update={"x": 62.0, "y": 40.0})),
        BallState(x=2.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_gk"),
    )
    obs_dist = build_agent_observation(gk, w_dist, AgentMemory(), pitch, obs_cfg)
    d_short = high_pol.decide_from_observation(obs_dist, TeamInstruction(build_up=BuildUpStyle.SHORT), pitch, cfg.physics)
    d_direct = high_pol.decide_from_observation(obs_dist, TeamInstruction(build_up=BuildUpStyle.DIRECT), pitch, cfg.physics)
    assert isinstance(d_short, GoalkeeperAction) and isinstance(d_direct, GoalkeeperAction)
    assert d_short.target_position == Position2D(x=18.0, y=42.0)
    assert d_direct.target_position == Position2D(x=52.0, y=28.0)

    # Defender line depth, compactness, and deep-ball recovery
    full_players = create_twenty_two_players("home", "away", pitch=pitch)
    w_mid = _world(full_players, BallState(x=65.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09"))
    w_deep = _world(full_players, BallState(x=25.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09"))
    r_low = assign_team_role_instructions(w_mid, "home", FormationName.FOUR_THREE_THREE, 0.25, 0.5, 0.5, pitch)
    r_high = assign_team_role_instructions(w_mid, "home", FormationName.FOUR_THREE_THREE, 0.80, 0.5, 0.5, pitch)
    r_wide = assign_team_role_instructions(w_mid, "home", FormationName.FOUR_THREE_THREE, 0.5, 0.5, 0.2, pitch)
    r_tight = assign_team_role_instructions(w_mid, "home", FormationName.FOUR_THREE_THREE, 0.5, 0.5, 0.9, pitch)
    r_deep = assign_team_role_instructions(w_deep, "home", FormationName.FOUR_THREE_THREE, 0.5, 0.5, 0.5, pitch)

    def _mean_def_x(roles) -> float:
        xs = [roles[p.player_id].anchor_position.x for p in full_players if p.team_id == "home" and p.role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB}]
        return sum(xs) / len(xs)

    def _width(roles) -> float:
        ys = [roles[p.player_id].anchor_position.y for p in full_players if p.team_id == "home" and p.role != PlayerRole.GK]
        return max(ys) - min(ys)

    assert _mean_def_x(r_high) > _mean_def_x(r_low) + 8.0
    assert _width(r_tight) < _width(r_wide) - 5.0
    assert _mean_def_x(r_deep) < _mean_def_x(r_high)
    assert r_high["home_00"].anchor_position.x > r_low["home_00"].anchor_position.x + 2.0


def test_step67_68_replay_compatibility_and_v2_1_determinism() -> None:
    saved_v1 = Path("experiments/results/step35_baseline_replay.json.gz")
    if saved_v1.is_file():
        assert replay_recorded_match(load_replay(saved_v1)).matched is True

    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=101)
    r1 = run_headless_match(config=cfg, seed=101, max_ticks=300, nominal_half_seconds=30.0, record_replay=True)
    r2 = run_headless_match(config=cfg, seed=101, max_ticks=300, nominal_half_seconds=30.0)
    assert r1.summary.final_state_hash == r2.summary.final_state_hash
    assert r1.summary.illegal_possession_states == 0
    assert r1.summary.boundary_violations == 0
    assert r1.replay is not None
    assert replay_recorded_match(r1.replay).matched is True
