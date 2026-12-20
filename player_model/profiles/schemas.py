"""Season-specific PlayerProfile data contracts honoring §§ 7–8."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.normalization.percentiles import (
    DEFAULT_MIN_COHORT_SIZE,
    DEFAULT_SMOOTHING_K_MINUTES,
    DerivedFeatureMetadata,
)
from simulation.coordinates import FiniteFloat
from simulation.player_state import PlayerRole

RatingSourceKind = Literal[
    "observed",
    "historical_blend",
    "positional_prior",
    "proxy",
    "role_default",
    "missing",
]
RatingCategoryName = Literal[
    "physical",
    "technical",
    "defensive",
    "mental",
    "goalkeeping",
    "behavioural",
]


class RatingCategoryEvidence(BaseModel):
    """Source, confidence, and estimate provenance for one rating category (Step 29)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: RatingCategoryName
    rating: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    source: RatingSourceKind
    confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    is_estimate: bool
    current_weight: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    historical_weight: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    prior_weight: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    notes: tuple[str, ...] = ()


class ProfileGenerationConfig(BaseModel):
    """Configurable normalization, shrinkage, and version parameters (§7.6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    smoothing_k_minutes: FiniteFloat = Field(default=DEFAULT_SMOOTHING_K_MINUTES, gt=0.0)
    min_cohort_size: int = Field(default=DEFAULT_MIN_COHORT_SIZE, ge=1)
    historical_decay: FiniteFloat = Field(default=0.65, gt=0.0, le=1.0)
    positional_prior_score: FiniteFloat = Field(default=0.50, ge=0.0, le=1.0)
    transformation_version: str = Field(default="1.0.0", min_length=1)
    profile_version: str = Field(default="1.0", min_length=1)


class ProfileDataQuality(BaseModel):
    """Sample confidence, missing fields, and proxy indicators for one profile (§7.6, §8)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    minutes_played: FiniteFloat = Field(ge=0.0)
    smoothing_k_minutes: FiniteFloat = Field(gt=0.0)
    missing_fields: tuple[str, ...] = ()
    missing_context: tuple[str, ...] = ()
    proxy_fields: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    is_synthetic_test_fixture: bool = False


class PlayerProfile(BaseModel):
    """Complete structured player-season profile preserving raw, derived, and quality metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    season: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    position: str = Field(min_length=1)
    canonical_role: PlayerRole
    primary_position: str = Field(min_length=1)
    minutes_played: FiniteFloat = Field(ge=0.0)
    raw_statistics: RawSeasonStatsRecord
    feature_row: PlayerFeatureRow
    technical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    physical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    tactical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    behaviour: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    defensive: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    mental: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    goalkeeping: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    attributes: dict[str, FiniteFloat] = Field(default_factory=dict)
    derived_features: dict[str, DerivedFeatureMetadata] = Field(default_factory=dict)
    role_policy_defaults: dict[str, FiniteFloat] = Field(default_factory=dict)
    rating_evidence: dict[str, RatingCategoryEvidence] = Field(default_factory=dict)
    is_estimated_profile: bool = False
    data_quality: ProfileDataQuality
    source_references: DataProvenance
    transformation_version: str = Field(default="1.0.0", min_length=1)
    profile_version: str = Field(default="1.0", min_length=1)


class PlayerProfileCohort(BaseModel):
    """Indexed collection of season-specific player profiles for inspection and lookup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    config: ProfileGenerationConfig
    source_references: DataProvenance
    profiles: tuple[PlayerProfile, ...] = ()

    def get_profile(self, player_id: str, team_id: str | None = None) -> PlayerProfile | None:
        """Select a player profile by player_id (and optional team_id)."""
        for profile in self.profiles:
            if profile.player_id == player_id and (
                team_id is None or profile.team_id == team_id
            ):
                return profile
        return None
