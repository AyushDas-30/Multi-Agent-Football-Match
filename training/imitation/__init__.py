"""Player-conditioned imitation learning dataset encoding, training, and checkpoints (§11.3)."""

from training.imitation.features import (
    FEATURE_SCHEMA_VERSION,
    IMITATION_FEATURE_NAMES,
    ON_BALL_ACTION_CLASSES,
    PASS_DIRECTION_CLASSES,
    RISK_CLASSES,
    encode_example_features,
    encode_observation_features,
)
from training.imitation.model import (
    ActionImitationNet,
    ImitationPrediction,
    predict_from_features,
)
from training.imitation.schemas import (
    ImitationArtifactMetadata,
    ImitationEvalMetrics,
    ImitationTrainingConfig,
)
from training.imitation.storage import (
    load_imitation_checkpoint,
    save_imitation_checkpoint,
)
from training.imitation.trainer import (
    ImitationTensorBatch,
    TrainedImitationBundle,
    build_imitation_tensors,
    evaluate_imitation_model,
    jensen_shannon_divergence,
    train_imitation_model,
)

__all__ = [
    "ActionImitationNet",
    "FEATURE_SCHEMA_VERSION",
    "IMITATION_FEATURE_NAMES",
    "ImitationArtifactMetadata",
    "ImitationEvalMetrics",
    "ImitationPrediction",
    "ImitationTensorBatch",
    "ImitationTrainingConfig",
    "ON_BALL_ACTION_CLASSES",
    "PASS_DIRECTION_CLASSES",
    "RISK_CLASSES",
    "TrainedImitationBundle",
    "build_imitation_tensors",
    "encode_example_features",
    "encode_observation_features",
    "evaluate_imitation_model",
    "jensen_shannon_divergence",
    "load_imitation_checkpoint",
    "predict_from_features",
    "save_imitation_checkpoint",
    "train_imitation_model",
]
