"""CTDE MAPPO training loop, PPO-clip updates, and rollout+update benchmark (§11.4, §18)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
import time
import tracemalloc

import numpy as np
import torch
from torch import nn

from agents.policies.rl_policy import NUM_RL_ACTIONS
from agents.policies.utility import UtilityWeightsConfig
from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.profiles.schemas import PlayerProfile
from training.imitation.model import ActionImitationNet
from training.mappo.buffer import MAPPOBuffer
from training.mappo.networks import CRITIC_INPUT_DIM, MAPPOActorNet, MAPPOCriticNet
from training.mappo.schemas import (
    MAPPOArtifactMetadata,
    MAPPOBenchmarkReport,
    MAPPOConfig,
    MAPPOUpdateMetrics,
)
from training.mappo.storage import TrainedMAPPOBundle, save_mappo_checkpoint
from training.rollout.encoding import AGENT_OBS_DIM, GLOBAL_STATE_DIM
from training.rollout.env import FootballMultiAgentEnv


def _resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def _pack_agent_tensors(
    obs_dict: Mapping[str, np.ndarray],
    masks_dict: Mapping[str, np.ndarray],
    global_state: np.ndarray,
    agent_ids: list[str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_arr = np.stack([obs_dict[aid] for aid in agent_ids], axis=0).astype(np.float32)
    mask_arr = np.stack([masks_dict[aid] for aid in agent_ids], axis=0).astype(bool)
    state_arr = np.broadcast_to(global_state[None, :], (len(agent_ids), GLOBAL_STATE_DIM)).copy()
    return (
        obs_arr,
        mask_arr,
        torch.as_tensor(obs_arr, dtype=torch.float32, device=device),
        torch.as_tensor(state_arr, dtype=torch.float32, device=device),
        torch.as_tensor(mask_arr, dtype=torch.bool, device=device),
    )


def _collect_rollout(
    env: FootballMultiAgentEnv,
    actor: MAPPOActorNet,
    critic: MAPPOCriticNet,
    buffer: MAPPOBuffer,
    obs_dict: dict[str, np.ndarray],
    masks_dict: dict[str, np.ndarray],
    episode_counter: list[int],
    config: MAPPOConfig,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    agent_ids = list(env.possible_agents)
    comp_sums: dict[str, float] = defaultdict(float)
    comp_count = 0

    for t in range(buffer.horizon):
        if not env.agents:
            episode_counter[0] += 1
            obs_dict, infos_r = env.reset(seed=config.seed + episode_counter[0])
            masks_dict = {aid: infos_r[aid]["action_mask"] for aid in agent_ids}

        global_state = env.state()
        obs_arr, mask_arr, obs_t, state_t, mask_t = _pack_agent_tensors(
            obs_dict, masks_dict, global_state, agent_ids, device
        )
        with torch.no_grad():
            chosen_t, logp_t, _ = actor.evaluate_actions(obs_t, mask_t)
            val_t = critic(state_t, obs_t)

        acts_np = chosen_t.cpu().numpy().astype(np.int64)
        logp_np = logp_t.cpu().numpy().astype(np.float32)
        val_np = val_t.cpu().numpy().astype(np.float32)

        action_map = {aid: int(acts_np[idx]) for idx, aid in enumerate(agent_ids)}
        next_obs, rew_dict, term_dict, trunc_dict, infos = env.step(action_map)

        rew_np = np.asarray([rew_dict.get(aid, 0.0) for aid in agent_ids], dtype=np.float32)
        done_np = np.asarray(
            [1.0 if (term_dict.get(aid, False) or trunc_dict.get(aid, False)) else 0.0 for aid in agent_ids],
            dtype=np.float32,
        )
        buffer.add_step(
            t,
            obs=obs_arr,
            global_state=global_state,
            action_masks=mask_arr,
            actions=acts_np,
            log_probs=logp_np,
            rewards=rew_np,
            values=val_np,
            dones=done_np,
        )
        for aid in agent_ids:
            bd = infos[aid]["reward_breakdown"]
            for k, v in bd.items():
                comp_sums[k] += float(v)
            comp_count += 1

        if env.agents:
            obs_dict = next_obs
            masks_dict = {aid: infos[aid]["action_mask"] for aid in agent_ids}
        else:
            obs_dict = {}
            masks_dict = {}

    if env.agents:
        _, _, last_obs_t, last_state_t, _ = _pack_agent_tensors(
            obs_dict, masks_dict, env.state(), agent_ids, device
        )
        with torch.no_grad():
            last_vals = critic(last_state_t, last_obs_t).cpu().numpy().astype(np.float32)
    else:
        last_vals = np.zeros(len(agent_ids), dtype=np.float32)

    comp_means = {k: v / max(1, comp_count) for k, v in sorted(comp_sums.items())}
    buffer.compute_gae(last_vals, gamma=config.gamma, gae_lambda=config.gae_lambda)
    return obs_dict, masks_dict, comp_means


def _run_ppo_epochs(
    actor: MAPPOActorNet,
    critic: MAPPOCriticNet,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    buffer: MAPPOBuffer,
    config: MAPPOConfig,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[float, float, float, float, float]:
    actor.train()
    critic.train()
    p_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []

    for _ in range(config.ppo_epochs):
        batches = buffer.iter_minibatches(
            config.minibatch_size,
            rng,
            device=device,
            normalize_advantages=config.normalize_advantages,
        )
        for obs_b, state_b, mask_b, act_b, old_lp_b, adv_b, ret_b in batches:
            _, new_lp, entropy = actor.evaluate_actions(obs_b, mask_b, actions=act_b)
            log_ratio = new_lp - old_lp_b
            ratio = torch.exp(log_ratio)

            pg1 = -adv_b * ratio
            pg2 = -adv_b * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()
            ent_loss = entropy.mean()
            actor_loss = pg_loss - config.entropy_coef * ent_loss

            actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
            actor_opt.step()

            v_pred = critic(state_b, obs_b)
            v_loss = 0.5 * ((v_pred - ret_b) ** 2).mean() * config.value_loss_coef
            critic_opt.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
            critic_opt.step()

            with torch.no_grad():
                approx_kl = torch.clamp(((ratio - 1.0) - log_ratio).mean(), min=0.0)
                clip_frac = ((ratio - 1.0).abs() > config.clip_coef).float().mean()
            p_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            entropies.append(float(ent_loss.item()))
            approx_kls.append(float(approx_kl.item()))
            clip_fracs.append(float(clip_frac.item()))

    actor.eval()
    critic.eval()
    return (
        float(np.mean(p_losses)),
        float(np.mean(v_losses)),
        float(np.mean(entropies)),
        float(np.mean(approx_kls)),
        float(np.mean(clip_fracs)),
    )


def _build_metadata(
    config: MAPPOConfig,
    env: FootballMultiAgentEnv,
    history: list[MAPPOUpdateMetrics],
    steps_executed: int,
    stopped_early: bool,
    profile_version: str,
    dataset_version: str,
) -> MAPPOArtifactMetadata:
    return MAPPOArtifactMetadata(
        model_version=f"mappo_{config.conditioning_mode.value}_s{config.seed}",
        obs_dim=AGENT_OBS_DIM,
        state_dim=GLOBAL_STATE_DIM,
        critic_input_dim=CRITIC_INPUT_DIM,
        num_actions=NUM_RL_ACTIONS,
        conditioning_mode=config.conditioning_mode,
        sim_engine_version=env.sim_config.engine_version,
        sim_schema_version=env.sim_config.schema_version,
        physics_config_version=env.sim_config.physics_config_version,
        rule_config_version=env.sim_config.rule_config_version,
        profile_version=profile_version,
        dataset_version=dataset_version,
        config=config,
        train_updates=len(history),
        total_env_steps_executed=steps_executed,
        stopped_early_by_budget=stopped_early,
        final_metrics=history[-1],
        update_history=tuple(history),
    )


def train_mappo(
    config: MAPPOConfig | None = None,
    *,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    utility_weights: UtilityWeightsConfig | None = None,
    imitation_model: ActionImitationNet | None = None,
    checkpoint_dir: str | Path | None = None,
    profile_version: str = "unconditioned",
    dataset_version: str = "self_play_only",
) -> TrainedMAPPOBundle:
    """Train CTDE parameter-shared MAPPO actor + centralized critic on FootballMultiAgentEnv."""
    cfg = config or MAPPOConfig()
    device = _resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = FootballMultiAgentEnv(
        cfg.env_config.model_copy(update={"seed": cfg.seed}),
        stat_profiles=stat_profiles,
        behaviour_profiles=behaviour_profiles,
        utility_weights=utility_weights,
        imitation_model=imitation_model,
    )
    actor = MAPPOActorNet(
        obs_dim=AGENT_OBS_DIM,
        hidden_dim=cfg.actor_hidden_dim,
        num_actions=NUM_RL_ACTIONS,
        conditioning_mode=cfg.conditioning_mode,
    ).to(device)
    critic = MAPPOCriticNet(
        state_dim=GLOBAL_STATE_DIM,
        obs_dim=AGENT_OBS_DIM,
        hidden_dim=cfg.critic_hidden_dim,
    ).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

    obs_dict, infos_0 = env.reset(seed=cfg.seed)
    masks_dict = {aid: infos_0[aid]["action_mask"] for aid in env.possible_agents}
    episode_counter = [0]
    history: list[MAPPOUpdateMetrics] = []
    steps_executed = 0
    update_idx = 0
    stopped_early = False
    t_start = time.perf_counter()

    while steps_executed < cfg.total_env_steps:
        if cfg.time_budget_seconds is not None and (time.perf_counter() - t_start) >= cfg.time_budget_seconds:
            if history:
                stopped_early = True
                break
        horizon = min(cfg.rollout_steps, cfg.total_env_steps - steps_executed)
        buffer = MAPPOBuffer(
            horizon=horizon,
            num_agents=len(env.possible_agents),
            obs_dim=AGENT_OBS_DIM,
            state_dim=GLOBAL_STATE_DIM,
            num_actions=NUM_RL_ACTIONS,
        )
        obs_dict, masks_dict, comp_means = _collect_rollout(
            env, actor, critic, buffer, obs_dict, masks_dict, episode_counter, cfg, device
        )
        pg_loss, v_loss, entropy, approx_kl, clip_frac = _run_ppo_epochs(
            actor, critic, actor_opt, critic_opt, buffer, cfg, rng, device
        )

        steps_executed += horizon
        update_idx += 1
        history.append(
            MAPPOUpdateMetrics(
                update_index=update_idx,
                env_steps=steps_executed,
                policy_loss=pg_loss,
                value_loss=v_loss,
                entropy=entropy,
                approx_kl=approx_kl,
                clip_fraction=clip_frac,
                mean_step_reward=float(np.mean(buffer.rewards)),
                mean_return=float(np.mean(buffer.returns)),
                reward_component_means=comp_means,
            )
        )
        if checkpoint_dir is not None and (
            update_idx % cfg.checkpoint_interval_updates == 0 or steps_executed >= cfg.total_env_steps
        ):
            meta = _build_metadata(
                cfg, env, history, steps_executed, stopped_early, profile_version, dataset_version
            )
            save_mappo_checkpoint(TrainedMAPPOBundle(actor=actor, critic=critic, metadata=meta), checkpoint_dir)

    if checkpoint_dir is not None and not history:
        raise RuntimeError("No MAPPO updates completed.")
    final_meta = _build_metadata(
        cfg, env, history, steps_executed, stopped_early, profile_version, dataset_version
    )
    bundle = TrainedMAPPOBundle(actor=actor.cpu().eval(), critic=critic.cpu().eval(), metadata=final_meta)
    if checkpoint_dir is not None:
        save_mappo_checkpoint(bundle, checkpoint_dir)
    return bundle


def benchmark_mappo_rollout_and_update(
    config: MAPPOConfig | None = None,
    *,
    rollout_steps: int = 16,
    ppo_epochs: int = 2,
    max_minutes_budget: float = 180.0,
) -> MAPPOBenchmarkReport:
    """Profile one rollout + PPO update cycle on target hardware before training (§18 Milestone 6)."""
    base_cfg = config or MAPPOConfig()
    cfg = base_cfg.model_copy(
        update={"rollout_steps": rollout_steps, "total_env_steps": rollout_steps, "ppo_epochs": ppo_epochs}
    )
    device = _resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = FootballMultiAgentEnv(cfg.env_config.model_copy(update={"seed": cfg.seed}))
    actor = MAPPOActorNet(
        obs_dim=AGENT_OBS_DIM,
        hidden_dim=cfg.actor_hidden_dim,
        num_actions=NUM_RL_ACTIONS,
        conditioning_mode=cfg.conditioning_mode,
    ).to(device)
    critic = MAPPOCriticNet(
        state_dim=GLOBAL_STATE_DIM,
        obs_dim=AGENT_OBS_DIM,
        hidden_dim=cfg.critic_hidden_dim,
    ).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    buffer = MAPPOBuffer(
        horizon=rollout_steps,
        num_agents=len(env.possible_agents),
        obs_dim=AGENT_OBS_DIM,
        state_dim=GLOBAL_STATE_DIM,
        num_actions=NUM_RL_ACTIONS,
    )

    tracemalloc.start()
    obs_dict, infos_0 = env.reset(seed=cfg.seed)
    masks_dict = {aid: infos_0[aid]["action_mask"] for aid in env.possible_agents}
    t0 = time.perf_counter()
    _collect_rollout(env, actor, critic, buffer, obs_dict, masks_dict, [0], cfg, device)
    t1 = time.perf_counter()
    _run_ppo_epochs(actor, critic, actor_opt, critic_opt, buffer, cfg, rng, device)
    t2 = time.perf_counter()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rollout_s = max(1e-6, t1 - t0)
    update_s = max(1e-6, t2 - t1)
    total_s = max(1e-6, t2 - t0)
    steps_per_sec = rollout_steps / total_s
    est_min_100k = (100_000.0 / steps_per_sec) / 60.0
    buf_mb = float(
        buffer.obs.nbytes + buffer.global_states.nbytes + buffer.action_masks.nbytes + buffer.rewards.nbytes * 6
    ) / (1024.0 * 1024.0)
    gpu_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if device.type == "cuda" and torch.cuda.is_available()
        else None
    )

    recs: list[str] = []
    if est_min_100k > max_minutes_budget:
        recs.append("Reduce batch/rollout size or increase action_repeat_ticks to keep 100k steps in budget.")
    if not recs:
        recs.append("MAPPO rollout + update throughput and memory fit cleanly within budget.")

    return MAPPOBenchmarkReport(
        device=str(device),
        rollout_steps=rollout_steps,
        controlled_agents=len(env.possible_agents),
        rollout_seconds=rollout_s,
        update_seconds=update_s,
        total_seconds=total_s,
        env_steps_per_sec=steps_per_sec,
        peak_traced_ram_mb=peak_bytes / (1024.0 * 1024.0),
        peak_gpu_mb=gpu_mb,
        estimated_minutes_per_100k_steps=est_min_100k,
        estimated_buffer_storage_mb=buf_mb,
        budget_ok=est_min_100k <= max_minutes_budget,
        recommendations=tuple(recs),
    )
