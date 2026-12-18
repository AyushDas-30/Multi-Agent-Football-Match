"""Typed contextual behavioural event and fingerprint schemas (§6.1C, §7.4, §11.3, §20.2)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import DataProvenance
from simulation.coordinates import CanonicalAngle, FiniteFloat, PITCH_LENGTH_METERS, PITCH_WIDTH_METERS
from simulation.player_state import PlayerRole


class BehaviouralActionLabel(str, Enum):
    """Canonical decision action labels extracted from historical event streams."""

    PASS = "pass"
    DRIBBLE = "dribble"
    CARRY = "carry"
    SHOOT = "shoot"
    CLEAR = "clear"
    PRESS = "press"
    TACKLE = "tackle"
    INTERCEPT = "intercept"
    RECOVERY = "recovery"
    BLOCK = "block"
    GOALKEEPER = "goalkeeper"
    FOUL = "foul"
    OTHER = "other"


class CoarseDecisionClass(str, Enum):
    """High-level imitation and behavioral distribution action classes (§11.3)."""

    PASS = "pass"
    DRIBBLE = "dribble"
    SHOOT = "shoot"
    CLEAR = "clear"
    DEFEND = "defend"
    OTHER = "other"


class PitchZone(str, Enum):
    """Three-by-three pitch zone discretization in the attacking-right frame."""

    DEF_LEFT = "def_left"
    DEF_CENTER = "def_center"
    DEF_RIGHT = "def_right"
    MID_LEFT = "mid_left"
    MID_CENTER = "mid_center"
    MID_RIGHT = "mid_right"
    ATT_LEFT = "att_left"
    ATT_CENTER = "att_center"
    ATT_RIGHT = "att_right"


class PassDirectionBin(str, Enum):
    """Discrete longitudinal pass direction categories (§20.2)."""

    FORWARD = "forward"
    SQUARE = "square"
    BACKWARD = "backward"


class PassLengthBin(str, Enum):
    """Discrete pass distance categories in metres (§20.2)."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class RiskTier(str, Enum):
    """Contextual decision risk tier for imitation targets (§11.3)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BehaviouralConfig(BaseModel):
    """Configurable thresholds and shrinkage settings for behavioural feature extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    smoothing_k_decisions: FiniteFloat = Field(default=60.0, gt=0.0)
    min_cohort_size: int = Field(default=3, ge=1)
    progressive_gain_m: FiniteFloat = Field(default=10.0, gt=0.0)
    short_pass_max_m: FiniteFloat = Field(default=15.0, gt=0.0)
    long_pass_min_m: FiniteFloat = Field(default=30.0, gt=0.0)
    forward_dx_threshold_m: FiniteFloat = Field(default=3.0, gt=0.0)
    backward_dx_threshold_m: FiniteFloat = Field(default=-3.0, lt=0.0)
    transformation_version: str = Field(default="1.0.0", min_length=1)


class ContextualBehaviourExample(BaseModel):
    """Single contextual decision example linking observation context to action label (§11.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    example_id: str = Field(min_length=1)
    match_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    period: int = Field(ge=1)
    timestamp_seconds: FiniteFloat = Field(ge=0.0)
    player_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    canonical_role: PlayerRole
    is_home: bool

    start_x_m: FiniteFloat = Field(ge=0.0, le=PITCH_LENGTH_METERS)
    start_y_m: FiniteFloat = Field(ge=0.0, le=PITCH_WIDTH_METERS)
    end_x_m: FiniteFloat | None = Field(default=None, ge=0.0, le=PITCH_LENGTH_METERS)
    end_y_m: FiniteFloat | None = Field(default=None, ge=0.0, le=PITCH_WIDTH_METERS)
    pitch_zone: PitchZone
    distance_to_goal_m: FiniteFloat = Field(ge=0.0)
    angle_to_goal_rad: CanonicalAngle
    displacement_m: FiniteFloat | None = Field(default=None, ge=0.0)
    forward_gain_m: FiniteFloat | None = None
    action_direction_rad: CanonicalAngle | None = None

    under_pressure: bool = False
    previous_event_type: str | None = None
    previous_action_label: BehaviouralActionLabel | None = None
    same_team_previous: bool | None = None
    seconds_since_previous_event: FiniteFloat | None = Field(default=None, ge=0.0)
    own_score: int = Field(ge=0)
    opponent_score: int = Field(ge=0)
    score_diff: int

    action_label: BehaviouralActionLabel
    coarse_decision: CoarseDecisionClass
    raw_event_type: str = Field(min_length=1)
    outcome_success: bool | None = None
    pass_direction_bin: PassDirectionBin | None = None
    pass_length_bin: PassLengthBin | None = None
    is_cross: bool = False
    is_progressive: bool = False
    shot_xg: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    risk_tier: RiskTier = RiskTier.MEDIUM


class PlayerBehaviouralProfile(BaseModel):
    """Event-derived player behavioural fingerprint separated from season totals (§2.6, §7.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    canonical_role: PlayerRole

    match_count: int = Field(ge=0)
    decision_count: int = Field(ge=0)
    on_ball_count: int = Field(ge=0)
    pass_count: int = Field(ge=0)
    dribble_carry_count: int = Field(ge=0)
    shot_count: int = Field(ge=0)
    defensive_count: int = Field(ge=0)

    on_ball_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    pass_direction_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    pass_length_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    zone_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)

    forward_pass_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    safe_pass_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    dribble_frequency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    shooting_tendency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    crossing_tendency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    risk_taking_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    defensive_aggression: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    ball_retention_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    pressing_tendency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    under_pressure_forward_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    under_pressure_dribble_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    final_third_shoot_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    mean_action_x_m: FiniteFloat | None = Field(default=None, ge=0.0, le=PITCH_LENGTH_METERS)
    mean_abs_width_offset_m: FiniteFloat | None = Field(default=None, ge=0.0)
    preferred_attacking_zones: tuple[PitchZone, ...] = ()

    normalized_tendencies: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    data_quality_notes: tuple[str, ...] = ()
    source_references: DataProvenance
    transformation_version: str = Field(default="1.0.0", min_length=1)


class BehaviouralDataset(BaseModel):
    """Collection of contextual examples and derived player behavioural fingerprints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    config: BehaviouralConfig
    source_references: DataProvenance
    transformation_version: str = Field(default="1.0.0", min_length=1)
    match_ids: tuple[str, ...] = ()
    examples: tuple[ContextualBehaviourExample, ...] = ()
    player_profiles: tuple[PlayerBehaviouralProfile, ...] = ()

    def get_player_behaviour(
        self, player_id: str, team_id: str | None = None
    ) -> PlayerBehaviouralProfile | None:
        """Select a player's behavioural fingerprint by ID (and optional team_id)."""
        for profile in self.player_profiles:
            if profile.player_id == player_id and (
                team_id is None or profile.team_id == team_id
            ):
                return profile
        return None
