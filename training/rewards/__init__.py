"""Modular §12 multi-agent RL reward computation and §12.5 safeguards."""

from training.rewards.calculator import RewardCalculator, compute_behaviour_kl_penalty
from training.rewards.schemas import (
    RewardComponentBreakdown,
    RewardWeightsConfig,
    StepRewardResult,
)

__all__ = [
    "RewardCalculator",
    "RewardComponentBreakdown",
    "RewardWeightsConfig",
    "StepRewardResult",
    "compute_behaviour_kl_penalty",
]
