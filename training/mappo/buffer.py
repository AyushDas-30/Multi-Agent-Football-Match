"""Trajectory rollout buffer and GAE advantage computation for CTDE MAPPO (§11.4)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch


class MAPPOBuffer:
    """Fixed-horizon multi-agent trajectory buffer storing transitions across all agents."""

    def __init__(
        self,
        horizon: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        num_actions: int,
    ) -> None:
        self.horizon = horizon
        self.num_agents = num_agents
        self.obs = np.zeros((horizon, num_agents, obs_dim), dtype=np.float32)
        self.global_states = np.zeros((horizon, num_agents, state_dim), dtype=np.float32)
        self.action_masks = np.ones((horizon, num_agents, num_actions), dtype=bool)
        self.actions = np.zeros((horizon, num_agents), dtype=np.int64)
        self.log_probs = np.zeros((horizon, num_agents), dtype=np.float32)
        self.rewards = np.zeros((horizon, num_agents), dtype=np.float32)
        self.values = np.zeros((horizon, num_agents), dtype=np.float32)
        self.dones = np.zeros((horizon, num_agents), dtype=np.float32)
        self.advantages = np.zeros((horizon, num_agents), dtype=np.float32)
        self.returns = np.zeros((horizon, num_agents), dtype=np.float32)

    def add_step(
        self,
        step_idx: int,
        *,
        obs: np.ndarray,
        global_state: np.ndarray,
        action_masks: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Store one simultaneous multi-agent transition across all controlled slots."""
        self.obs[step_idx] = obs
        self.global_states[step_idx] = np.broadcast_to(
            global_state[None, :], self.global_states[step_idx].shape
        )
        self.action_masks[step_idx] = action_masks
        self.actions[step_idx] = actions
        self.log_probs[step_idx] = log_probs
        self.rewards[step_idx] = rewards
        self.values[step_idx] = values
        self.dones[step_idx] = dones

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute vectorized GAE(lambda) advantages and discounted returns cleanly."""
        last_gae = np.zeros(self.num_agents, dtype=np.float32)
        for t in reversed(range(self.horizon)):
            next_values = last_values if t == self.horizon - 1 else self.values[t + 1]
            next_nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * next_nonterminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def iter_minibatches(
        self,
        minibatch_size: int,
        rng: np.random.Generator,
        *,
        device: torch.device,
        normalize_advantages: bool = True,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """Yield shuffled (obs, state, mask, act, logp, adv, ret) minibatches."""
        total = self.horizon * self.num_agents
        obs_flat = self.obs.reshape(total, -1)
        state_flat = self.global_states.reshape(total, -1)
        mask_flat = self.action_masks.reshape(total, -1)
        act_flat = self.actions.reshape(total)
        logp_flat = self.log_probs.reshape(total)
        adv_flat = self.advantages.reshape(total).copy()
        ret_flat = self.returns.reshape(total)

        if normalize_advantages and total > 1:
            std = float(np.std(adv_flat))
            if std > 1e-8:
                adv_flat = (adv_flat - float(np.mean(adv_flat))) / std

        indices = rng.permutation(total)
        step = max(1, min(minibatch_size, total))
        for start in range(0, total, step):
            batch_idx = indices[start : start + step]
            yield (
                torch.as_tensor(obs_flat[batch_idx], dtype=torch.float32, device=device),
                torch.as_tensor(state_flat[batch_idx], dtype=torch.float32, device=device),
                torch.as_tensor(mask_flat[batch_idx], dtype=torch.bool, device=device),
                torch.as_tensor(act_flat[batch_idx], dtype=torch.long, device=device),
                torch.as_tensor(logp_flat[batch_idx], dtype=torch.float32, device=device),
                torch.as_tensor(adv_flat[batch_idx], dtype=torch.float32, device=device),
                torch.as_tensor(ret_flat[batch_idx], dtype=torch.float32, device=device),
            )
