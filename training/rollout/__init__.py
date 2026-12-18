"""Multi-agent PettingZoo-compatible rollout API, state encoders, and hardware benchmarks (§5, §19)."""

from training.rollout.benchmark import benchmark_rollout
from training.rollout.encoding import (
    AGENT_OBS_DIM,
    AGENT_OBS_NAMES,
    GLOBAL_STATE_DIM,
    encode_global_state,
    encode_multi_agent_observation,
)
from training.rollout.env import FootballMultiAgentEnv, extract_conditioning_for_players
from training.rollout.schemas import (
    BoxSpaceSpec,
    ControlledTeamsMode,
    DiscreteSpaceSpec,
    MultiAgentEnvConfig,
    OpponentPolicyMode,
    RolloutBenchmarkReport,
)

__all__ = [
    "AGENT_OBS_DIM",
    "AGENT_OBS_NAMES",
    "BoxSpaceSpec",
    "ControlledTeamsMode",
    "DiscreteSpaceSpec",
    "FootballMultiAgentEnv",
    "GLOBAL_STATE_DIM",
    "MultiAgentEnvConfig",
    "OpponentPolicyMode",
    "RolloutBenchmarkReport",
    "benchmark_rollout",
    "encode_global_state",
    "encode_multi_agent_observation",
    "extract_conditioning_for_players",
]
