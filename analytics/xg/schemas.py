"""Typed shot feature, xG prediction, and calibration metadata schemas (§15.1)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat


class ShotFeatures(BaseModel):
    """Interpretable shot geometry and context features used for logistic xG scoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    distance_m: FiniteFloat = Field(ge=0.0)
    goal_angle_rad: FiniteFloat = Field(ge=0.0, le=3.2)
    is_open_play: bool = True
    is_header: bool = False
    under_pressure: bool = False
    gk_distance_m: FiniteFloat | None = Field(default=None, ge=0.0)
    assist_type: str = "open_play"


class ShotXGResult(BaseModel):
    """Single shot xG estimate with provenance and feature snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    xg: FiniteFloat = Field(ge=0.0, le=1.0)
    features: ShotFeatures
    model_version: str = Field(min_length=1)


class XGModelMetadata(BaseModel):
    """Calibration and provenance metadata for the logistic xG estimator (§15.1, §24.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    goal_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    brier_score: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    log_loss: FiniteFloat | None = Field(default=None, ge=0.0)
    mean_predicted_xg: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    l2_penalty: FiniteFloat = Field(default=0.5, ge=0.0)
    training_seasons: tuple[str, ...] = ()
    data_cutoff: str | None = None
    feature_definitions: dict[str, str] = Field(default_factory=dict)
    calibration_bins: tuple[dict[str, float | int], ...] = ()
    artifact_sha256: str | None = None
    intercept: FiniteFloat
    coefficients: dict[str, FiniteFloat]
