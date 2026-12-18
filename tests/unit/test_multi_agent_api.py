"""Unit and integration tests for Step 19 multi-agent API, rewards, and rollout (§11.4, §12, §19)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.memory import AgentMemory
from agents.observations import AgentObservation
from agents.player_agent import create_rl_agents
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from agents.policies.rl_policy import (
    NUM_RL_ACTIONS,
    RLActionChoice,
    RLPolicy,
    compute_rl_action_mask,
    decode_rl_action,
)
from agents.policies.utility import UtilityPolicy
from simulation.actions.schemas import ActionType, ClearAction, GoalkeeperAction
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig, SimulationConfig, TimingConfig
from simulation.coordinates import Position2D
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPeriod, MatchPlayPhase, create_kickoff_world_state
from tactics.formations import create_twenty_two_players
from tactics.instructions import TacticalMode, TeamInstruction
from training.imitation.model import ActionImitationNet
from training.rewards import (
    RewardCalculator,
    RewardWeightsConfig,
    compute_behaviour_kl_penalty,
)
from training.rollout import (
    AGENT_OBS_DIM,
    GLOBAL_STATE_DIM,
    ControlledTeamsMode,
    FootballMultiAgentEnv,
    MultiAgentEnvConfig,
    OpponentPolicyMode,
    RolloutBenchmarkReport,
    benchmark_rollout,
)
from training.rollout.__main__ import main as rollout_cli_main


def test_rl_policy_action_masks_decoding_and_fallback() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    rl_agents = create_rl_agents(players, pitch=pitch, physics=physics)
    assert len(rl_agents) == 22

    world = create_kickoff_world_state(
        match_id="test_mask_match",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
    )
    live_players = tuple(
        p.model_copy(update={"x": 62.0, "y": 34.0}) if p.player_id == "home_10" else p
        for p in world.players
    )
    live_world = world.model_copy(
        update={
            "play_phase": MatchPlayPhase.LIVE,
            "restart": None,
            "players": live_players,
            "ball": world.ball.model_copy(
                update={
                    "x": 62.0,
                    "y": 34.0,
                    "possession_state": BallPossessionState.CONTROLLED,
                    "owner_id": "home_10",
                }
            ),
        }
    )

    instr = TeamInstruction()
    st_agent = rl_agents["home_10"]
    st_obs = st_agent.observe(live_world)
    util_pol = UtilityPolicy(pitch=pitch, physics=physics)
    gk_pol = SimpleGoalkeeperPolicy()

    mask_on_ball = compute_rl_action_mask(st_obs, instr, AgentMemory(), util_pol, gk_pol)
    assert mask_on_ball.shape == (NUM_RL_ACTIONS,)
    assert mask_on_ball[int(RLActionChoice.HOLD_OR_ANCHOR)]
    assert mask_on_ball[int(RLActionChoice.DRIBBLE_FORWARD)]
    assert mask_on_ball[int(RLActionChoice.CLEAR_BALL)]
    assert not mask_on_ball[int(RLActionChoice.TACKLE_CARRIER)]
    assert not mask_on_ball[int(RLActionChoice.MOVE_SUPPORT)]

    fallback_act, used_fb = decode_rl_action(
        RLActionChoice.TACKLE_CARRIER, st_obs, instr, AgentMemory(), util_pol, gk_pol
    )
    assert used_fb is True
    assert fallback_act.action_type == ActionType.HOLD

    # Defender off-ball mask enables MOVE_SUPPORT / MOVE_COVER and disables on-ball actions.
    cb_obs = rl_agents["home_02"].observe(live_world)
    mask_off_ball = compute_rl_action_mask(cb_obs, instr, AgentMemory(), util_pol, gk_pol)
    assert mask_off_ball[int(RLActionChoice.HOLD_OR_ANCHOR)]
    assert mask_off_ball[int(RLActionChoice.MOVE_SUPPORT)]
    assert mask_off_ball[int(RLActionChoice.MOVE_COVER)]
    assert not mask_off_ball[int(RLActionChoice.PASS_FORWARD)]
    assert not mask_off_ball[int(RLActionChoice.SHOOT_GOAL)]

    # GK delegates exclusively to SimpleGoalkeeperPolicy.
    gk_obs = rl_agents["home_00"].observe(live_world)
    gk_mask = compute_rl_action_mask(gk_obs, instr, AgentMemory(), util_pol, gk_pol)
    assert int(gk_mask.sum()) == 1 and gk_mask[int(RLActionChoice.HOLD_OR_ANCHOR)]
    gk_act, gk_fb = decode_rl_action(0, gk_obs, instr, AgentMemory(), util_pol, gk_pol)
    assert gk_fb is False
    assert isinstance(gk_act, GoalkeeperAction)

    # RLPolicy selector and queued priority work deterministically.
    rl_pol = RLPolicy(
        pitch=pitch,
        physics=physics,
        selector=lambda _o, _i, _m, _mask: int(RLActionChoice.CLEAR_BALL),
    )
    chosen = rl_pol.select_action(st_obs, instr, AgentMemory())
    assert chosen.action_type == ActionType.CLEAR
    rl_pol.set_pending_action(RLActionChoice.HOLD_OR_ANCHOR)
    queued_act = rl_pol.select_action(st_obs, instr, AgentMemory())
    assert queued_act.action_type == ActionType.HOLD


def test_reward_deduplication_frequency_invariance_and_safeguards() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    w_kick = create_kickoff_world_state(
        match_id="test_reward_match",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
    )
    w0 = w_kick.model_copy(
        update={
            "play_phase": MatchPlayPhase.LIVE,
            "restart": None,
            "ball": w_kick.ball.model_copy(
                update={"possession_state": BallPossessionState.CONTROLLED, "owner_id": "home_06"}
            ),
        }
    )
    all_ids = [p.player_id for p in w0.players]

    # 1) Event deduplication safeguard: same event_id paid strictly once across calls.
    calc = RewardCalculator(pitch=pitch)
    calc.reset(all_ids)
    goal_evt = MatchEvent(
        event_id="goal_10_home",
        tick=10,
        match_time_seconds=0.5,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.GOAL,
        team_id="home",
        player_id="home_10",
        outcome=EventOutcome.GOAL,
    )
    r1 = calc.evaluate_tick(
        world_before=w0,
        world_after=w0,
        events=(goal_evt,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    r2 = calc.evaluate_tick(
        world_before=w0,
        world_after=w0,
        events=(goal_evt,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    assert r1.rewards["home_10"] == pytest.approx(10.0)
    assert r1.rewards["away_10"] == pytest.approx(-10.0)
    assert r2.rewards["home_10"] == pytest.approx(0.0)

    # 2) Decision-frequency invariance safeguard (§12.5):
    # Comparing action_repeat_ticks=1 (4 steps) vs action_repeat_ticks=4 (1 step) over same 0.20 s trajectory.
    sim_cfg = SimulationConfig(timing=TimingConfig(player_decision_interval_ticks=1))
    env_fast = FootballMultiAgentEnv(
        MultiAgentEnvConfig(seed=17, action_repeat_ticks=1, max_ticks=40),
        sim_config=sim_cfg,
    )
    env_slow = FootballMultiAgentEnv(
        MultiAgentEnvConfig(seed=17, action_repeat_ticks=4, max_ticks=40),
        sim_config=sim_cfg,
    )
    env_fast.reset(seed=17)
    env_slow.reset(seed=17)
    fixed_actions = {aid: int(RLActionChoice.HOLD_OR_ANCHOR) for aid in env_fast.agents}
    for _ in range(4):
        env_fast.step(fixed_actions)
    env_slow.step(fixed_actions)

    totals_fast = env_fast.last_reward_totals()
    totals_slow = env_slow.last_reward_totals()
    for aid in env_fast.possible_agents:
        assert totals_fast[aid].total == pytest.approx(totals_slow[aid].total, abs=1e-9)
        assert totals_fast[aid].continuous_positioning == pytest.approx(
            totals_slow[aid].continuous_positioning, abs=1e-9
        )

    # 3) Safeguard: non-progressive sideways pass earns 0 progression reward; off-role long shot penalized.
    calc.reset(all_ids)
    side_pass = MatchEvent(
        event_id="pass_side_1",
        tick=12,
        match_time_seconds=0.6,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.PASS,
        team_id="home",
        player_id="home_06",
        start_position=Position2D(x=50.0, y=30.0),
        end_position=Position2D(x=51.0, y=42.0),
    )
    w_recv = w0.model_copy(update={"ball": w0.ball.model_copy(update={"owner_id": "home_07"})})
    calc.evaluate_tick(
        world_before=w0,
        world_after=w_recv,
        events=(side_pass,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    assert calc.episode_totals["home_06"].individual_progressive_pass == pytest.approx(0.0)

    cb_long_shot = MatchEvent(
        event_id="shot_cb_1",
        tick=13,
        match_time_seconds=0.65,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.SHOT,
        team_id="home",
        player_id="home_02",
        start_position=Position2D(x=40.0, y=34.0),
    )
    res_cb = calc.evaluate_tick(
        world_before=w0,
        world_after=w0,
        events=(cb_long_shot,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    assert res_cb.breakdowns["home_02"].individual_chance == pytest.approx(0.0)
    assert res_cb.breakdowns["home_02"].individual_risk_penalty == pytest.approx(-0.3)

    # 3b) Progressive pass completion (+0.5), close central shot (+1.5), and tackle turnover (+0.5/-0.5).
    prog_pass = MatchEvent(
        event_id="pass_prog_1",
        tick=14,
        match_time_seconds=0.7,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.PASS,
        team_id="home",
        player_id="home_06",
        start_position=Position2D(x=50.0, y=34.0),
        end_position=Position2D(x=68.0, y=34.0),
    )
    res_prog = calc.evaluate_tick(
        world_before=w0,
        world_after=w_recv,
        events=(prog_pass,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    assert res_prog.breakdowns["home_06"].individual_progressive_pass == pytest.approx(0.5)

    good_shot = MatchEvent(
        event_id="shot_st_1",
        tick=15,
        match_time_seconds=0.75,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.SHOT,
        team_id="home",
        player_id="home_10",
        start_position=Position2D(x=92.0, y=34.0),
    )
    w_tackle = w0.model_copy(
        update={
            "tick": 15,
            "ball": w0.ball.model_copy(
                update={"possession_state": BallPossessionState.CONTROLLED, "owner_id": "away_05"}
            ),
        }
    )
    res_good = calc.evaluate_tick(
        world_before=w0,
        world_after=w_tackle,
        events=(good_shot,),
        contacts=(),
        instructions={},
        proposed_actions={},
        elapsed_seconds=0.05,
        agent_ids=all_ids,
    )
    assert res_good.breakdowns["home_10"].individual_chance == pytest.approx(1.5)
    assert res_good.breakdowns["away_05"].individual_defense == pytest.approx(0.5)
    assert res_good.breakdowns["home_06"].individual_turnover == pytest.approx(-0.5)

    # 4) Behavioural KL penalty vanishes for matching distributions and grows under divergence.
    mask = np.asarray([True, True, False], dtype=bool)
    p = np.asarray([0.7, 0.3, 0.9], dtype=np.float64)
    q = np.asarray([0.1, 0.9, 0.0], dtype=np.float64)
    assert compute_behaviour_kl_penalty(p, p, mask) == pytest.approx(0.0, abs=1e-9)
    assert compute_behaviour_kl_penalty(p, q, mask) > 0.2


def test_multi_agent_env_ctde_determinism_halftime_and_truncation() -> None:
    model = ActionImitationNet()
    cfg = MultiAgentEnvConfig(
        seed=21,
        controlled_teams=ControlledTeamsMode.HOME,
        opponent_policy=OpponentPolicyMode.IMITATION,
        action_repeat_ticks=4,
        max_ticks=80,
        nominal_half_seconds=10.0,
        reward_weights=RewardWeightsConfig(behaviour_kl_coef=0.1),
    )
    env_a = FootballMultiAgentEnv(cfg, imitation_model=model)
    env_b = FootballMultiAgentEnv(cfg, imitation_model=model)
    assert len(env_a.possible_agents) == 10
    assert env_a.observation_space(env_a.possible_agents[0]).shape == (AGENT_OBS_DIM,)
    assert env_a.state_space.shape == (GLOBAL_STATE_DIM,)

    obs_a, infos_a = env_a.reset(seed=21)
    obs_b, _ = env_b.reset(seed=21)
    assert len(obs_a) == 10
    for aid in env_a.agents:
        assert env_a.observation_space(aid).contains(obs_a[aid])
        assert np.allclose(obs_a[aid], obs_b[aid])
        assert infos_a[aid]["action_mask"].dtype == bool

    state_0 = env_a.state()
    assert env_a.state_space.contains(state_0)

    rng_a = np.random.default_rng(100)
    rng_b = np.random.default_rng(100)
    last_terms: dict[str, bool] = {}
    last_truncs: dict[str, bool] = {}
    while env_a.agents:
        masks_a = env_a.action_masks()
        acts_a = {aid: env_a.action_space(aid).sample(rng_a, mask=masks_a[aid]) for aid in env_a.agents}
        acts_b = {aid: env_b.action_space(aid).sample(rng_b, mask=env_b.action_masks()[aid]) for aid in env_b.agents}
        obs_a, rew_a, last_terms, last_truncs, _ = env_a.step(acts_a)
        obs_b, rew_b, _, _, _ = env_b.step(acts_b)
        for aid in obs_a:
            assert np.allclose(obs_a[aid], obs_b[aid])
            assert rew_a[aid] == pytest.approx(rew_b[aid])

    assert any(last_terms.values()) or any(last_truncs.values())
    assert env_a.agents == []

    # Verify tactical instruction changes affect encoded local observations (c_i conditioning).
    env_c = FootballMultiAgentEnv(MultiAgentEnvConfig(seed=33, controlled_teams=ControlledTeamsMode.BOTH))
    assert len(env_c.possible_agents) == 20
    obs_bal, _ = env_c.reset(seed=33)
    aid0 = env_c.possible_agents[0]
    raw0 = env_c.agent_observation(aid0)
    from training.rollout.encoding import encode_multi_agent_observation
    from player_model.embeddings.conditioning import extract_conditioning_vector

    vec_hi = encode_multi_agent_observation(
        raw0,
        extract_conditioning_vector(None, role=raw0.role),
        TeamInstruction(mode=TacticalMode.HIGH_PRESS, pressing_intensity=0.95),
        env_c.pitch,
    )
    assert not np.allclose(obs_bal[aid0], vec_hi)

    # Verify _compute_step_behaviour_kl handles both discrete choices and concrete Actions on has_ball=True.
    env_kl = FootballMultiAgentEnv(cfg, imitation_model=model)
    env_kl.reset(seed=21)
    env_kl._last_raw_obs[aid0] = env_kl._last_raw_obs[aid0].model_copy(update={"has_ball": True})
    kl_scores = env_kl._compute_step_behaviour_kl(
        {aid0: int(RLActionChoice.PASS_FORWARD), "home_02": ClearAction(direction=0.0, power=0.8)}
    )
    assert aid0 in kl_scores and kl_scores[aid0] >= 0.0


def test_rollout_benchmark_and_cli(capsys) -> None:
    report = benchmark_rollout(
        MultiAgentEnvConfig(seed=9, controlled_teams=ControlledTeamsMode.BOTH, action_repeat_ticks=4),
        num_steps=12,
        seed=9,
    )
    assert report.steps_benchmarked == 12
    assert report.ticks_executed == 48
    assert report.env_steps_per_sec > 0.0
    assert report.sim_ticks_per_sec > 0.0
    assert report.peak_traced_ram_mb >= 0.0

    rc = rollout_cli_main(["--steps", "10", "--seed", "5", "--controlled-teams", "home"])
    assert rc == 0
    parsed = RolloutBenchmarkReport.model_validate_json(capsys.readouterr().out)
    assert parsed.controlled_agents == 10
    assert parsed.steps_benchmarked == 10
