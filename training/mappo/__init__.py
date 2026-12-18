"""CTDE Multi-Agent PPO training, buffers, networks, checkpoints, and hardware benchmark (§11.4)."""

from training.mappo.buffer import MAPPOBuffer
from training.mappo.networks import (
    CRITIC_INPUT_DIM,
    MAPPOActorNet,
    MAPPOCriticNet,
    apply_conditioning_mode,
)
from training.mappo.policy import create_mappo_agents, make_mappo_selector
from training.mappo.schemas import (
    ActorConditioningMode,
    MAPPOArtifactMetadata,
    MAPPOBenchmarkReport,
    MAPPOConfig,
    MAPPOUpdateMetrics,
    load_mappo_config,
)
from training.mappo.storage import (
    TrainedMAPPOBundle,
    load_mappo_actor,
    load_mappo_checkpoint,
    save_mappo_checkpoint,
)
from training.mappo.trainer import (
    benchmark_mappo_rollout_and_update,
    train_mappo,
)

__all__ = [
    "ActorConditioningMode",
    "CRITIC_INPUT_DIM",
    "MAPPOActorNet",
    "MAPPOArtifactMetadata",
    "MAPPOBenchmarkReport",
    "MAPPOBuffer",
    "MAPPOConfig",
    "MAPPOCriticNet",
    "MAPPOUpdateMetrics",
    "TrainedMAPPOBundle",
    "apply_conditioning_mode",
    "benchmark_mappo_rollout_and_update",
    "create_mappo_agents",
    "load_mappo_actor",
    "load_mappo_checkpoint",
    "load_mappo_config",
    "make_mappo_selector",
    "save_mappo_checkpoint",
    "train_mappo",
]
