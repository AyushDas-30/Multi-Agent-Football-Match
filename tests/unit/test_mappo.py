"""Unit and integration tests for Step 20 CTDE MAPPO, checkpoints, benchmark, and E3 (§11.4, §18, §20)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from player_model.behaviour import build_behavioural_dataset, split_behaviour_by_matches
from player_model.behaviour.schemas import BehaviouralConfig
from simulation.engine import SimulationEngine
from simulation.pitch import Pitch
from simulation.replay.period_transition import pick_kickoff_taker, place_kickoff_taker_at_center
from simulation.world_state import create_kickoff_world_state
from tactics.formations import create_twenty_two_players
from training.evaluation import (
    FidelityEvaluationConfig,
    PolicyVariant,
    RealismThresholdConfig,
    compare_policy_variants,
)
from training.mappo import (
    CRITIC_INPUT_DIM,
    ActorConditioningMode,
    MAPPOActorNet,
    MAPPOArtifactMetadata,
    MAPPOBenchmarkReport,
    MAPPOBuffer,
    MAPPOConfig,
    MAPPOCriticNet,
    apply_conditioning_mode,
    benchmark_mappo_rollout_and_update,
    create_mappo_agents,
    load_mappo_actor,
    load_mappo_checkpoint,
    load_mappo_config,
    train_mappo,
)
from training.mappo.__main__ import main as mappo_cli_main
from training.rollout.encoding import AGENT_OBS_DIM, AGENT_OBS_NAMES, GLOBAL_STATE_DIM
from training.rollout.schemas import ControlledTeamsMode, MultiAgentEnvConfig
from tests.unit.test_behavioural_fidelity_evaluation import _make_eval_bundle


def test_conditioning_modes_masked_logits_and_gae_boundary() -> None:
    obs = torch.ones((4, AGENT_OBS_DIM), dtype=torch.float32) * 0.9
    base_obs = apply_conditioning_mode(obs, ActorConditioningMode.SHARED_BASE)
    role_obs = apply_conditioning_mode(obs, ActorConditioningMode.SHARED_ROLE)
    player_obs = apply_conditioning_mode(obs, ActorConditioningMode.SHARED_PLAYER)

    role_idx = AGENT_OBS_NAMES.index("role_mid")
    pass_idx = AGENT_OBS_NAMES.index("passing")
    assert float(base_obs[0, role_idx]) == pytest.approx(0.0)
    assert float(base_obs[0, pass_idx]) == pytest.approx(0.5)
    assert float(role_obs[0, role_idx]) == pytest.approx(0.9)
    assert float(role_obs[0, pass_idx]) == pytest.approx(0.5)
    assert torch.allclose(player_obs, obs)

    actor = MAPPOActorNet(obs_dim=AGENT_OBS_DIM, hidden_dim=32, num_actions=12)
    mask = torch.zeros((4, 12), dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 5] = True
    chosen, logp, ent = actor.evaluate_actions(obs, mask)
    assert set(chosen.tolist()).issubset({0, 5})
    assert torch.all(torch.isfinite(logp)) and torch.all(ent >= 0.0)

    critic = MAPPOCriticNet(state_dim=GLOBAL_STATE_DIM, obs_dim=AGENT_OBS_DIM, hidden_dim=32)
    assert critic.input_dim == CRITIC_INPUT_DIM
    vals = critic(torch.zeros((4, GLOBAL_STATE_DIM)), obs)
    assert vals.shape == (4,)

    # GAE must not bootstrap across a done=1.0 terminal transition.
    buf = MAPPOBuffer(horizon=2, num_agents=2, obs_dim=AGENT_OBS_DIM, state_dim=GLOBAL_STATE_DIM, num_actions=12)
    buf.rewards[0] = np.array([1.0, 1.0], dtype=np.float32)
    buf.rewards[1] = np.array([5.0, 5.0], dtype=np.float32)
    buf.values[0] = np.array([0.2, 0.2], dtype=np.float32)
    buf.values[1] = np.array([10.0, 10.0], dtype=np.float32)
    buf.dones[0] = np.array([1.0, 0.0], dtype=np.float32)
    buf.dones[1] = np.array([0.0, 0.0], dtype=np.float32)
    buf.compute_gae(np.array([0.0, 0.0], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    assert float(buf.advantages[0, 0]) == pytest.approx(0.8, abs=1e-5)
    assert float(buf.advantages[0, 1]) > 5.0

    batches = list(buf.iter_minibatches(2, np.random.default_rng(7), device=torch.device("cpu")))
    assert len(batches) == 2


def test_mappo_determinism_checkpoints_decentralized_execution_and_budget(tmp_path: Path) -> None:
    cfg = MAPPOConfig(
        seed=42,
        conditioning_mode=ActorConditioningMode.SHARED_PLAYER,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        total_env_steps=16,
        rollout_steps=8,
        ppo_epochs=2,
        minibatch_size=32,
        checkpoint_interval_updates=1,
        env_config=MultiAgentEnvConfig(
            seed=42,
            controlled_teams=ControlledTeamsMode.HOME,
            action_repeat_ticks=4,
            max_ticks=80,
        ),
    )
    ckpt_a = tmp_path / "run_a"
    b1 = train_mappo(cfg, checkpoint_dir=ckpt_a)
    b2 = train_mappo(cfg)
    assert b1.metadata.train_updates == 2
    assert b1.metadata.total_env_steps_executed == 16
    assert b1.metadata.final_metrics.policy_loss == pytest.approx(b2.metadata.final_metrics.policy_loss)
    assert b1.metadata.final_metrics.value_loss == pytest.approx(b2.metadata.final_metrics.value_loss)

    assert (ckpt_a / "mappo_actor.pt").exists()
    assert (ckpt_a / "mappo_critic.pt").exists()
    assert (ckpt_a / "mappo_metadata.json").exists()
    assert (ckpt_a / "model_card.md").exists()

    # Decentralized reload uses actor only without centralized critic.
    actor_only, meta = load_mappo_actor(ckpt_a)
    assert meta.conditioning_mode == ActorConditioningMode.SHARED_PLAYER
    full_reloaded = load_mappo_checkpoint(ckpt_a)
    sample_obs = np.zeros(AGENT_OBS_DIM, dtype=np.float32)
    sample_mask = np.ones(12, dtype=bool)
    assert actor_only.select_rl_action(sample_obs, sample_mask) == b1.actor.select_rl_action(
        sample_obs, sample_mask
    )
    assert full_reloaded.metadata.train_updates == 2

    # Run decentralized agents in authoritative SimulationEngine for 32 ticks.
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    taker = pick_kickoff_taker(players, "home", pitch)
    placed = place_kickoff_taker_at_center(players, taker.player_id, pitch)
    world0 = create_kickoff_world_state("mappo_sim", "home", "away", placed, pitch, taker_id=taker.player_id)
    agents = create_mappo_agents(placed, pitch, actor=actor_only)
    engine = SimulationEngine(initial_world=world0, agents=agents, pitch=pitch)
    for _ in range(32):
        engine.step()
    assert engine.world.tick == 32

    # Tight time_budget_seconds cleanly triggers early stop after first completed update.
    budget_cfg = cfg.model_copy(update={"total_env_steps": 64, "time_budget_seconds": 0.0001})
    early_bundle = train_mappo(budget_cfg)
    assert early_bundle.metadata.stopped_early_by_budget is True
    assert early_bundle.metadata.train_updates < 8


def test_mappo_yaml_config_benchmark_cli_and_e3_evaluation(tmp_path: Path, capsys) -> None:
    yaml_cfg = load_mappo_config("training/configs/mappo_default.yaml")
    assert yaml_cfg.conditioning_mode == ActorConditioningMode.SHARED_PLAYER
    assert yaml_cfg.total_env_steps == 256

    bench = benchmark_mappo_rollout_and_update(yaml_cfg, rollout_steps=6, ppo_epochs=1)
    assert bench.rollout_steps == 6
    assert bench.env_steps_per_sec > 0.0
    assert bench.rollout_seconds > 0.0 and bench.update_seconds > 0.0

    rc_bench = mappo_cli_main(["--benchmark-only", "--rollout-steps", "4", "--epochs", "1"])
    assert rc_bench == 0
    parsed_bench = MAPPOBenchmarkReport.model_validate_json(capsys.readouterr().out)
    assert parsed_bench.rollout_steps == 4

    out_dir = tmp_path / "cli_mappo"
    rc_train = mappo_cli_main(
        [
            "--steps",
            "8",
            "--rollout-steps",
            "4",
            "--epochs",
            "1",
            "--conditioning",
            "shared_role",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_train == 0
    meta = MAPPOArtifactMetadata.model_validate_json(
        (out_dir / "mappo_metadata.json").read_text(encoding="utf-8")
    )
    assert meta.conditioning_mode == ActorConditioningMode.SHARED_ROLE
    assert meta.total_env_steps_executed == 8

    # E3 comparison: Utility AI vs MAPPO inside Step 18 fidelity harness.
    actor, _ = load_mappo_actor(out_dir)
    bundle = _make_eval_bundle()
    beh_ds = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=20.0, min_cohort_size=1),
        require_real_data=False,
    )
    split = split_behaviour_by_matches(beh_ds, val_match_ids=("m2",), test_match_ids=("m3",))
    eval_cfg = FidelityEvaluationConfig(
        seeds=(3, 4),
        max_ticks_per_match=80,
        nominal_half_seconds=20.0,
        verify_replay=True,
        thresholds=RealismThresholdConfig(max_action_jsd=0.95, pass_completion_min=0.0),
    )
    report = compare_policy_variants(
        [PolicyVariant.FULL_UTILITY, PolicyVariant.MAPPO],
        reference_dataset=split.test,
        conditioning_dataset=split.train,
        mappo_actor=actor,
        eval_config=eval_cfg,
    )
    assert PolicyVariant.MAPPO.value in report.variant_results
    mappo_res = report.variant_results[PolicyVariant.MAPPO.value]
    assert mappo_res.total_illegal_possession == 0
    assert mappo_res.total_boundary_violations == 0
    assert mappo_res.total_replay_mismatches == 0
