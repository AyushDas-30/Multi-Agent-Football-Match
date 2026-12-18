"""Rule-based and learning player policies."""

from __future__ import annotations

from typing import Any

from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from agents.policies.rl_policy import (
    NUM_RL_ACTIONS,
    RL_ACTION_NAMES,
    RLActionChoice,
    RLPolicy,
    compute_rl_action_mask,
    decode_rl_action,
)
from agents.policies.rule_based import RuleBasedPolicy
from agents.policies.utility import ScoredActionCandidate, UtilityPolicy, UtilityWeightsConfig

__all__ = [
    "ImitationPolicy",
    "NUM_RL_ACTIONS",
    "RLActionChoice",
    "RLPolicy",
    "RL_ACTION_NAMES",
    "RuleBasedPolicy",
    "ScoredActionCandidate",
    "SimpleGoalkeeperPolicy",
    "UtilityPolicy",
    "UtilityWeightsConfig",
    "compute_rl_action_mask",
    "decode_rl_action",
]


def __getattr__(name: str) -> Any:
    if name == "ImitationPolicy":
        from agents.policies.imitation import ImitationPolicy

        return ImitationPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
