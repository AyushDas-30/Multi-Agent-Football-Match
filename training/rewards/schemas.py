"""Typed reward weight configs, itemized component breakdowns, and safeguards (§12)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat


class RewardWeightsConfig(BaseModel):
    """Configurable §12 team, individual, continuous, and KL-behaviour reward weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # §12.1 Team outcome & territorial value rewards
    team_goal: FiniteFloat = 10.0
    team_concede: FiniteFloat = -10.0
    team_event_scale: FiniteFloat = Field(default=1.0, ge=0.0)
    team_progression_per_meter: FiniteFloat = Field(default=0.02, ge=0.0)

    # §12.2 Individual quality-gated event rewards
    progressive_pass: FiniteFloat = 0.5
    progressive_pass_min_gain_m: FiniteFloat = Field(default=8.0, ge=0.0)
    successful_tackle: FiniteFloat = 0.5
    interception: FiniteFloat = 0.5
    high_quality_chance: FiniteFloat = 1.5
    high_quality_shot_max_dist_m: FiniteFloat = Field(default=24.0, gt=1.0)
    high_quality_shot_max_angle_rad: FiniteFloat = Field(default=0.75, gt=0.0)
    possession_loss: FiniteFloat = -0.5
    risky_or_rejected_action: FiniteFloat = -0.3

    # §12.2 Continuous per-second rates (always scaled by elapsed_seconds per §12.5)
    role_positioning_per_sec: FiniteFloat = Field(default=0.2, ge=0.0)
    role_positioning_scale_m: FiniteFloat = Field(default=15.0, gt=1.0)
    pressing_per_sec: FiniteFloat = Field(default=0.1, ge=0.0)
    pressing_distance_m: FiniteFloat = Field(default=7.5, gt=0.5)

    # §12.3 Behavioural KL regularization against reference policy distribution
    behaviour_kl_coef: FiniteFloat = Field(default=0.0, ge=0.0)
    behaviour_kl_smoothing: FiniteFloat = Field(default=1e-4, gt=0.0)


class RewardComponentBreakdown(BaseModel):
    """Component-wise itemized reward ledger for §12.5 ablation logging."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_goal: FiniteFloat = 0.0
    team_progression: FiniteFloat = 0.0
    individual_progressive_pass: FiniteFloat = 0.0
    individual_defense: FiniteFloat = 0.0
    individual_chance: FiniteFloat = 0.0
    individual_turnover: FiniteFloat = 0.0
    individual_risk_penalty: FiniteFloat = 0.0
    continuous_positioning: FiniteFloat = 0.0
    continuous_pressing: FiniteFloat = 0.0
    behaviour_kl: FiniteFloat = 0.0

    @property
    def total(self) -> float:
        """Sum of all itemized reward components."""
        return float(
            self.team_goal
            + self.team_progression
            + self.individual_progressive_pass
            + self.individual_defense
            + self.individual_chance
            + self.individual_turnover
            + self.individual_risk_penalty
            + self.continuous_positioning
            + self.continuous_pressing
            + self.behaviour_kl
        )

    def merged(self, other: RewardComponentBreakdown) -> RewardComponentBreakdown:
        """Return component-wise sum of two breakdowns."""
        return RewardComponentBreakdown(
            team_goal=self.team_goal + other.team_goal,
            team_progression=self.team_progression + other.team_progression,
            individual_progressive_pass=(
                self.individual_progressive_pass + other.individual_progressive_pass
            ),
            individual_defense=self.individual_defense + other.individual_defense,
            individual_chance=self.individual_chance + other.individual_chance,
            individual_turnover=self.individual_turnover + other.individual_turnover,
            individual_risk_penalty=self.individual_risk_penalty + other.individual_risk_penalty,
            continuous_positioning=self.continuous_positioning + other.continuous_positioning,
            continuous_pressing=self.continuous_pressing + other.continuous_pressing,
            behaviour_kl=self.behaviour_kl + other.behaviour_kl,
        )


class StepRewardResult(BaseModel):
    """Per-agent total and itemized rewards computed across one environment step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rewards: dict[str, FiniteFloat]
    breakdowns: dict[str, RewardComponentBreakdown]
    processed_event_ids: tuple[str, ...] = ()
