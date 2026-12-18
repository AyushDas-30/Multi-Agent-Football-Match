"""CTDE parameter-shared masked actor and centralized critic networks (§11.4)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.policies.rl_policy import NUM_RL_ACTIONS
from training.imitation.features import _CONDITIONING_FIELD_ORDER
from training.mappo.schemas import ActorConditioningMode
from training.rollout.encoding import AGENT_OBS_DIM, AGENT_OBS_NAMES, GLOBAL_STATE_DIM

_ROLE_INDICES: tuple[int, ...] = tuple(
    idx for idx, name in enumerate(AGENT_OBS_NAMES) if name.startswith("role_gk") or name in {"role_def", "role_mid", "role_fwd"}
)
_PLAYER_COND_INDICES: tuple[int, ...] = tuple(
    idx for idx, name in enumerate(AGENT_OBS_NAMES) if name in set(_CONDITIONING_FIELD_ORDER)
)
CRITIC_INPUT_DIM: int = GLOBAL_STATE_DIM + AGENT_OBS_DIM


def apply_conditioning_mode(
    obs: torch.Tensor,
    mode: ActorConditioningMode,
) -> torch.Tensor:
    """Mask role and/or player conditioning dimensions in-place on a copy for §11.4/E7."""
    if mode == ActorConditioningMode.SHARED_PLAYER:
        return obs
    out = obs.clone()
    if mode == ActorConditioningMode.SHARED_BASE and _ROLE_INDICES:
        out[..., list(_ROLE_INDICES)] = 0.0
    if _PLAYER_COND_INDICES:
        out[..., list(_PLAYER_COND_INDICES)] = 0.5
    return out


class MAPPOActorNet(nn.Module):
    """Decentralized parameter-shared actor mapping (o_i, z_i, c_i) -> masked discrete logits."""

    def __init__(
        self,
        obs_dim: int = AGENT_OBS_DIM,
        hidden_dim: int = 64,
        num_actions: int = NUM_RL_ACTIONS,
        conditioning_mode: ActorConditioningMode = ActorConditioningMode.SHARED_PLAYER,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.conditioning_mode = conditioning_mode
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute action logits with optional invalid-action -1e9 masking."""
        conditioned = apply_conditioning_mode(obs, self.conditioning_mode)
        logits = self.net(conditioned)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        return logits

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate discrete actions under masked Categorical policy."""
        logits = self.forward(obs, action_mask)
        dist = Categorical(logits=logits)
        chosen = dist.sample() if actions is None else actions.long()
        return chosen, dist.log_prob(chosen), dist.entropy()

    def select_rl_action(
        self,
        obs_vec: np.ndarray,
        action_mask: np.ndarray,
        *,
        stochastic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Run decentralized single-agent action selection without centralized critic."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=device).unsqueeze(0)
            logits = self.forward(obs_t, mask_t).squeeze(0)
            if not stochastic:
                choice = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                probs = probs / probs.sum()
                active_rng = rng if rng is not None else np.random.default_rng()
                choice = int(active_rng.choice(self.num_actions, p=probs))
        if was_training:
            self.train()
        return choice


class MAPPOCriticNet(nn.Module):
    """Centralized CTDE value network observing global match state + agent context."""

    def __init__(
        self,
        state_dim: int = GLOBAL_STATE_DIM,
        obs_dim: int = AGENT_OBS_DIM,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.input_dim = state_dim + obs_dim
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_state: torch.Tensor, agent_obs: torch.Tensor) -> torch.Tensor:
        """Return scalar centralized state value estimate of shape (batch,)."""
        joined = torch.cat([global_state, agent_obs], dim=-1)
        return self.net(joined).squeeze(-1)
