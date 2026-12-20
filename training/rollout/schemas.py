"""Typed multi-agent environment configuration, space specs, and rollout benchmark schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from simulation.config import PHYSICS_VERSION_V1
from simulation.coordinates import FiniteFloat
from tactics.formations import FormationName
from training.rewards.schemas import RewardWeightsConfig


class ControlledTeamsMode(str, Enum):
    """Which teams are exposed as RL-controlled agents in FootballMultiAgentEnv."""

    BOTH = "both"
    HOME = "home"
    AWAY = "away"


class OpponentPolicyMode(str, Enum):
    """Policy driving non-RL teams when controlling only one side."""

    RULE_BASED = "rule_based"
    UTILITY = "utility"
    IMITATION = "imitation"


class DiscreteSpaceSpec(BaseModel):
    """Typed discrete action space compatible with Gymnasium Discrete spaces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int = Field(ge=1)

    def contains(self, action: int | np.integer) -> bool:
        """Return True when integer action lies in [0, n)."""
        if isinstance(action, bool):
            return False
        try:
            idx = int(action)
        except (TypeError, ValueError):
            return False
        return 0 <= idx < self.n

    def sample(self, rng: np.random.Generator | None = None, mask: np.ndarray | None = None) -> int:
        """Sample a valid integer action, respecting optional boolean mask."""
        active_rng = rng if rng is not None else np.random.default_rng()
        if mask is not None:
            valid = np.flatnonzero(np.asarray(mask, dtype=bool))
            if valid.size > 0:
                return int(active_rng.choice(valid))
        return int(active_rng.integers(0, self.n))

    def to_gymnasium_space(self) -> Any:
        """Convert to gymnasium.spaces.Discrete when gymnasium is installed."""
        import gymnasium as gym  # type: ignore[import-not-found]

        return gym.spaces.Discrete(self.n)


class BoxSpaceSpec(BaseModel):
    """Typed continuous box observation/state space compatible with Gymnasium Box."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: tuple[int, ...]
    low: FiniteFloat = -1.0
    high: FiniteFloat = 1.0
    dtype: str = "float32"

    def contains(self, array: np.ndarray) -> bool:
        """Return True when array matches shape, finiteness, and bounds."""
        arr = np.asarray(array)
        if arr.shape != self.shape or not np.all(np.isfinite(arr)):
            return False
        return bool(np.all(arr >= self.low - 1e-6) and np.all(arr <= self.high + 1e-6))

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample a uniformly random tensor inside [low, high]."""
        active_rng = rng if rng is not None else np.random.default_rng()
        return active_rng.uniform(self.low, self.high, size=self.shape).astype(self.dtype)

    def to_gymnasium_space(self) -> Any:
        """Convert to gymnasium.spaces.Box when gymnasium is installed."""
        import gymnasium as gym  # type: ignore[import-not-found]

        return gym.spaces.Box(
            low=np.full(self.shape, self.low, dtype=self.dtype),
            high=np.full(self.shape, self.high, dtype=self.dtype),
            shape=self.shape,
            dtype=np.dtype(self.dtype),
        )


class MultiAgentEnvConfig(BaseModel):
    """Configuration for deterministic simultaneous FootballMultiAgentEnv episodes (§11.4, §19)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    physics_config_version: str = PHYSICS_VERSION_V1
    controlled_teams: ControlledTeamsMode = ControlledTeamsMode.BOTH
    control_goalkeepers: bool = False
    opponent_policy: OpponentPolicyMode = OpponentPolicyMode.UTILITY
    action_repeat_ticks: int = Field(default=4, ge=1)
    max_ticks: int = Field(default=1200, ge=10)
    nominal_half_seconds: FiniteFloat = Field(default=30.0, gt=5.0)
    use_tactical_controllers: bool = True
    include_behaviour: bool = True
    pressure_radius_m: FiniteFloat = Field(default=4.5, gt=0.5)
    home_formation: FormationName = FormationName.FOUR_THREE_THREE
    away_formation: FormationName = FormationName.FOUR_THREE_THREE
    reward_weights: RewardWeightsConfig = Field(default_factory=RewardWeightsConfig)


class RolloutBenchmarkReport(BaseModel):
    """Hardware throughput, peak RAM/GPU memory, and budget report (§18 Milestone 6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str
    steps_benchmarked: int = Field(ge=1)
    ticks_executed: int = Field(ge=1)
    controlled_agents: int = Field(ge=1)
    elapsed_seconds: FiniteFloat = Field(gt=0.0)
    env_steps_per_sec: FiniteFloat = Field(gt=0.0)
    sim_ticks_per_sec: FiniteFloat = Field(gt=0.0)
    peak_traced_ram_mb: FiniteFloat = Field(ge=0.0)
    process_rss_mb: FiniteFloat | None = Field(default=None, ge=0.0)
    peak_gpu_mb: FiniteFloat | None = Field(default=None, ge=0.0)
    estimated_minutes_per_100k_steps: FiniteFloat = Field(ge=0.0)
    estimated_buffer_storage_mb_per_10k_steps: FiniteFloat = Field(ge=0.0)
    budget_ok: bool
    recommendations: tuple[str, ...] = ()
