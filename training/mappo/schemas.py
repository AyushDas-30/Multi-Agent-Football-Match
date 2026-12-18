"""Typed MAPPO hyperparameters, metrics, hardware benchmark, and manifests (§11.4, §24.2)."""

from __future__ import annotations

from enum import Enum
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
import yaml

from simulation.coordinates import FiniteFloat
from training.rollout.schemas import MultiAgentEnvConfig


class ActorConditioningMode(str, Enum):
    """Supported parameter-sharing conditioning ablations (§11.4, §20.4 E7)."""

    SHARED_BASE = "shared_base"
    SHARED_ROLE = "shared_role"
    SHARED_PLAYER = "shared_player"


class MAPPOConfig(BaseModel):
    """Configuration for CTDE MAPPO parameter-shared training and hardware budgets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    conditioning_mode: ActorConditioningMode = ActorConditioningMode.SHARED_PLAYER
    actor_hidden_dim: int = Field(default=64, ge=16)
    critic_hidden_dim: int = Field(default=128, ge=16)
    total_env_steps: int = Field(default=256, ge=4)
    rollout_steps: int = Field(default=32, ge=2)
    ppo_epochs: int = Field(default=4, ge=1)
    minibatch_size: int = Field(default=128, ge=4)
    gamma: FiniteFloat = Field(default=0.99, gt=0.0, le=1.0)
    gae_lambda: FiniteFloat = Field(default=0.95, ge=0.0, le=1.0)
    clip_coef: FiniteFloat = Field(default=0.20, gt=0.0, lt=1.0)
    value_loss_coef: FiniteFloat = Field(default=0.50, gt=0.0)
    entropy_coef: FiniteFloat = Field(default=0.01, ge=0.0)
    actor_lr: FiniteFloat = Field(default=3e-4, gt=0.0)
    critic_lr: FiniteFloat = Field(default=5e-4, gt=0.0)
    max_grad_norm: FiniteFloat = Field(default=0.50, gt=0.0)
    normalize_advantages: bool = True
    checkpoint_interval_updates: int = Field(default=2, ge=1)
    time_budget_seconds: FiniteFloat | None = Field(default=None, gt=0.0)
    device: str = "cpu"
    env_config: MultiAgentEnvConfig = Field(default_factory=MultiAgentEnvConfig)


class MAPPOUpdateMetrics(BaseModel):
    """Diagnostics captured after each PPO rollout-and-update cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    update_index: int = Field(ge=1)
    env_steps: int = Field(ge=1)
    policy_loss: FiniteFloat
    value_loss: FiniteFloat
    entropy: FiniteFloat
    approx_kl: FiniteFloat = Field(ge=0.0)
    clip_fraction: FiniteFloat = Field(ge=0.0, le=1.0)
    mean_step_reward: FiniteFloat
    mean_return: FiniteFloat
    reward_component_means: dict[str, FiniteFloat] = Field(default_factory=dict)


class MAPPOBenchmarkReport(BaseModel):
    """Hardware throughput and memory profile covering one rollout + PPO update (§18)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str
    rollout_steps: int = Field(ge=1)
    controlled_agents: int = Field(ge=1)
    rollout_seconds: FiniteFloat = Field(gt=0.0)
    update_seconds: FiniteFloat = Field(gt=0.0)
    total_seconds: FiniteFloat = Field(gt=0.0)
    env_steps_per_sec: FiniteFloat = Field(gt=0.0)
    peak_traced_ram_mb: FiniteFloat = Field(ge=0.0)
    peak_gpu_mb: FiniteFloat | None = Field(default=None, ge=0.0)
    estimated_minutes_per_100k_steps: FiniteFloat = Field(ge=0.0)
    estimated_buffer_storage_mb: FiniteFloat = Field(ge=0.0)
    budget_ok: bool
    recommendations: tuple[str, ...] = ()


class MAPPOArtifactMetadata(BaseModel):
    """Full §24.2 reproducibility manifest persisted alongside saved MAPPO weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = Field(min_length=1)
    obs_dim: int = Field(ge=1)
    state_dim: int = Field(ge=1)
    critic_input_dim: int = Field(ge=1)
    num_actions: int = Field(ge=1)
    conditioning_mode: ActorConditioningMode
    sim_engine_version: str = Field(min_length=1)
    sim_schema_version: str = Field(min_length=1)
    physics_config_version: str = Field(min_length=1)
    rule_config_version: str = Field(min_length=1)
    profile_version: str = "unconditioned"
    dataset_version: str = "self_play_only"
    config: MAPPOConfig
    train_updates: int = Field(ge=1)
    total_env_steps_executed: int = Field(ge=1)
    stopped_early_by_budget: bool = False
    final_metrics: MAPPOUpdateMetrics
    update_history: tuple[MAPPOUpdateMetrics, ...] = ()


def load_mappo_config(config_path: str | Path) -> MAPPOConfig:
    """Load and validate MAPPOConfig from a YAML or JSON configuration file."""
    path = Path(config_path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(raw)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml, .yml, or .json.")
    return MAPPOConfig.model_validate(payload)
