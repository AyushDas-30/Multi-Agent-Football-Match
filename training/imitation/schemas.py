"""Typed configuration, evaluation metrics, and artifact metadata for imitation learning (§11.3, §24.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import DataProvenance
from simulation.coordinates import FiniteFloat


class ImitationTrainingConfig(BaseModel):
    """Hyperparameters and reproducibility configuration for supervised action imitation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hidden_dim: int = Field(default=64, ge=8, le=512)
    dropout: FiniteFloat = Field(default=0.10, ge=0.0, lt=0.8)
    learning_rate: FiniteFloat = Field(default=3e-3, gt=0.0, le=1.0)
    weight_decay: FiniteFloat = Field(default=1e-4, ge=0.0)
    batch_size: int = Field(default=64, ge=1)
    epochs: int = Field(default=25, ge=1)
    seed: int = Field(default=42, ge=0)
    class_weighting: Literal["none", "inverse_sqrt", "balanced"] = "none"
    pass_dir_loss_weight: FiniteFloat = Field(default=0.35, ge=0.0)
    risk_loss_weight: FiniteFloat = Field(default=0.25, ge=0.0)
    pressure_radius_m: FiniteFloat = Field(default=4.5, gt=0.0)
    min_player_eval_examples: int = Field(default=8, ge=1)
    include_behaviour_conditioning: bool = True
    model_version: str = Field(default="imitation_mlp_v1", min_length=1)


class ImitationEvalMetrics(BaseModel):
    """Action prediction, calibration, and distribution-alignment metrics (§11.3, §20.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(ge=0)
    action_accuracy: FiniteFloat = Field(ge=0.0, le=1.0)
    action_macro_f1: FiniteFloat = Field(ge=0.0, le=1.0)
    action_nll: FiniteFloat = Field(ge=0.0)
    action_brier_score: FiniteFloat = Field(ge=0.0)
    action_ece: FiniteFloat = Field(ge=0.0, le=1.0)
    pass_dir_accuracy: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    risk_accuracy: FiniteFloat = Field(ge=0.0, le=1.0)
    empirical_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    predicted_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    action_distribution_jsd: FiniteFloat = Field(ge=0.0, le=1.0)
    per_player_jsd_mean: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    conditioning_ablation_delta_nll: FiniteFloat | None = None


class ImitationArtifactMetadata(BaseModel):
    """Complete §24.2 reproducibility manifest and provenance card for trained imitation checkpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = Field(min_length=1)
    feature_schema_version: str = Field(default="1.0.0", min_length=1)
    feature_names: tuple[str, ...]
    action_labels: tuple[str, ...]
    pass_direction_labels: tuple[str, ...]
    risk_labels: tuple[str, ...]
    config: ImitationTrainingConfig
    behaviour_mode: str = Field(min_length=1)
    transformation_version: str = Field(min_length=1)
    profile_version: str = Field(min_length=1)
    train_match_ids: tuple[str, ...] = ()
    val_match_ids: tuple[str, ...] = ()
    test_match_ids: tuple[str, ...] = ()
    best_epoch: int = Field(ge=1)
    source_references: DataProvenance
    train_metrics: ImitationEvalMetrics
    val_metrics: ImitationEvalMetrics
    test_metrics: ImitationEvalMetrics | None = None
