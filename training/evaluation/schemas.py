"""Typed evaluation protocol, realism thresholds, and fidelity report schemas (§20)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.coordinates import FiniteFloat, Position2D
from simulation.player_state import PlayerRole
from tactics.formations import FormationName


class PolicyVariant(str, Enum):
    """Supported decision policy variants for controlled §20.4 experiments."""

    RULE_BASED = "rule_based"
    ROLE_ONLY_UTILITY = "role_only_utility"
    STATS_ONLY_UTILITY = "stats_only_utility"
    FULL_UTILITY = "full_utility"
    IMITATION = "imitation"
    IMITATION_PRIOR = "imitation_prior"
    MAPPO = "mappo"


class RealismThresholdConfig(BaseModel):
    """Frozen pre-test validity, realism, and divergence bounds (§20.4 lines 2030–2036)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shots_min: FiniteFloat = Field(default=0.0, ge=0.0)
    shots_max: FiniteFloat = Field(default=40.0, gt=0.0)
    goals_min: FiniteFloat = Field(default=0.0, ge=0.0)
    goals_max: FiniteFloat = Field(default=10.0, gt=0.0)
    pass_completion_min: FiniteFloat = Field(default=0.25, ge=0.0, le=1.0)
    pass_completion_max: FiniteFloat = Field(default=0.98, ge=0.0, le=1.0)
    require_zero_illegal_possession: bool = True
    require_zero_replay_mismatches: bool = True
    require_zero_boundary_violations: bool = True
    max_action_jsd: FiniteFloat = Field(default=0.30, gt=0.0, le=1.0)
    min_player_decisions: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _check_ranges(self) -> RealismThresholdConfig:
        if self.shots_min > self.shots_max:
            raise ValueError("shots_min must be <= shots_max.")
        if self.goals_min > self.goals_max:
            raise ValueError("goals_min must be <= goals_max.")
        if self.pass_completion_min > self.pass_completion_max:
            raise ValueError("pass_completion_min must be <= pass_completion_max.")
        return self


class FidelityEvaluationConfig(BaseModel):
    """Frozen multi-seed simulation scenario configuration (§20.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: tuple[int, ...] = Field(default=(11, 22, 33), min_length=2)
    max_ticks_per_match: int = Field(default=1200, ge=40)
    nominal_half_seconds: FiniteFloat = Field(default=30.0, gt=5.0)
    home_formation: FormationName = FormationName.FOUR_THREE_THREE
    away_formation: FormationName = FormationName.FOUR_FOUR_TWO
    prior_blend_weight: FiniteFloat = Field(default=1.5, ge=0.0)
    stochastic_imitation: bool = True
    use_tactical_controllers: bool = True
    verify_replay: bool = True
    thresholds: RealismThresholdConfig = Field(default_factory=RealismThresholdConfig)


class ConfidenceInterval(BaseModel):
    """Sample summary with mean, standard deviation, and 95% confidence bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean: FiniteFloat
    std: FiniteFloat = Field(ge=0.0)
    ci95_low: FiniteFloat
    ci95_high: FiniteFloat
    n: int = Field(ge=1)


class SimulatedPlayerMetrics(BaseModel):
    """Aggregated simulated behavioural signature for one player across all seeds (§20.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    reference_player_id: str | None = None
    role: PlayerRole
    on_ball_decisions: int = Field(ge=0)
    total_decisions: int = Field(ge=0)
    pass_count: int = Field(ge=0)
    dribble_count: int = Field(ge=0)
    shot_count: int = Field(ge=0)
    clear_count: int = Field(ge=0)
    press_count: int = Field(ge=0)
    on_ball_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    pass_direction_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    pass_length_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    zone_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    shot_distances_m: tuple[FiniteFloat, ...] = ()
    shot_locations: tuple[Position2D, ...] = ()
    forward_pass_rate: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    dribble_frequency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    shooting_tendency: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    pressing_share: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    mean_action_x_m: FiniteFloat | None = Field(default=None, ge=0.0, le=105.0)
    mean_abs_width_offset_m: FiniteFloat | None = Field(default=None, ge=0.0)


class MatchSimulationValidityReport(BaseModel):
    """Single-seed §20.1 simulation validity and §20.3 tactical summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    ticks_executed: int = Field(ge=0)
    sim_minutes: FiniteFloat = Field(gt=0.0)
    illegal_possession_states: int = Field(ge=0)
    boundary_violations: int = Field(ge=0)
    replay_verified: bool
    replay_mismatch_count: int = Field(ge=0)
    shots: int = Field(ge=0)
    goals: int = Field(ge=0)
    shots_per90: FiniteFloat = Field(ge=0.0)
    goals_per90: FiniteFloat = Field(ge=0.0)
    passes_attempted: int = Field(ge=0)
    passes_completed: int = Field(ge=0)
    pass_completion_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    home_possession_share: FiniteFloat = Field(ge=0.0, le=1.0)
    team_compactness_mean_m: FiniteFloat = Field(ge=0.0)


class BehaviouralFidelityMetrics(BaseModel):
    """Multi-dimensional §20.2 behavioural fidelity metrics comparing simulated vs real events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sim_on_ball_decisions: int = Field(ge=0)
    ref_on_ball_decisions: int = Field(ge=0)
    sim_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    ref_action_distribution: dict[str, FiniteFloat] = Field(default_factory=dict)
    action_distribution_jsd: FiniteFloat = Field(ge=0.0, le=1.0)
    action_distribution_kl: FiniteFloat | None = Field(default=None, ge=0.0)
    pass_direction_jsd: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    pass_length_jsd: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    zone_jsd: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    spatial_emd_x_m: FiniteFloat | None = Field(default=None, ge=0.0)
    spatial_emd_y_m: FiniteFloat | None = Field(default=None, ge=0.0)
    shot_location_emd_m: FiniteFloat | None = Field(default=None, ge=0.0)
    dribble_frequency_diff: FiniteFloat | None = None
    pressing_share_diff: FiniteFloat | None = None
    per_player_jsd_mean: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    role_action_jsd: dict[str, FiniteFloat] = Field(default_factory=dict)
    tendency_correlations: dict[str, FiniteFloat | None] = Field(default_factory=dict)


class VariantEvaluationResult(BaseModel):
    """Full multi-seed evaluation summary for one PolicyVariant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: PolicyVariant
    behaviour_mode: str = Field(min_length=1)
    seed_reports: tuple[MatchSimulationValidityReport, ...]
    shots_ci: ConfidenceInterval
    goals_ci: ConfidenceInterval
    shots_per90_ci: ConfidenceInterval
    goals_per90_ci: ConfidenceInterval
    pass_completion_ci: ConfidenceInterval
    total_illegal_possession: int = Field(ge=0)
    total_boundary_violations: int = Field(ge=0)
    total_replay_mismatches: int = Field(ge=0)
    fidelity: BehaviouralFidelityMetrics
    realism_checks_passed: bool
    failed_checks: tuple[str, ...] = ()


class ComparativeFidelityReport(BaseModel):
    """Controlled comparison of candidate policies against a role-only baseline (§20.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: FidelityEvaluationConfig
    baseline_variant: PolicyVariant
    reference_competition: str = Field(min_length=1)
    reference_season: str = Field(min_length=1)
    reference_match_ids: tuple[str, ...] = ()
    variant_results: dict[str, VariantEvaluationResult]
    divergence_improvements_over_baseline: dict[str, FiniteFloat] = Field(default_factory=dict)
    passed_fidelity_claim: bool
    claim_level_supported: str
    notes: tuple[str, ...] = ()
