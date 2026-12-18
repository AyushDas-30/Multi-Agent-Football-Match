"""Typed simulation configuration schema and file loader."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from simulation.actions.schemas import ActionType
from simulation.coordinates import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS, FiniteFloat
from simulation.player_state import MovementConstraints


class PitchConfig(BaseModel):
    """Pitch and goal geometry dimensions in metres (FIFA standard defaults)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    length_m: FiniteFloat = Field(default=PITCH_LENGTH_METERS, gt=0.0)
    width_m: FiniteFloat = Field(default=PITCH_WIDTH_METERS, gt=0.0)
    goal_width_m: FiniteFloat = Field(default=7.32, gt=0.0)
    goal_height_m: FiniteFloat = Field(default=2.44, gt=0.0)
    penalty_area_length_m: FiniteFloat = Field(default=16.5, gt=0.0)
    penalty_area_width_m: FiniteFloat = Field(default=40.32, gt=0.0)
    goal_area_length_m: FiniteFloat = Field(default=5.5, gt=0.0)
    goal_area_width_m: FiniteFloat = Field(default=18.32, gt=0.0)
    penalty_spot_distance_m: FiniteFloat = Field(default=11.0, gt=0.0)
    center_circle_radius_m: FiniteFloat = Field(default=9.15, gt=0.0)
    corner_arc_radius_m: FiniteFloat = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_pitch_markings(self) -> "PitchConfig":
        if not (
            self.goal_width_m
            < self.goal_area_width_m
            < self.penalty_area_width_m
            <= self.width_m
        ):
            raise ValueError("Pitch width hierarchy must satisfy goal < goal_area < penalty_area <= width.")
        if not (
            self.goal_area_length_m
            < self.penalty_spot_distance_m
            < self.penalty_area_length_m
            < self.length_m / 2.0
        ):
            raise ValueError("Pitch length hierarchy must fit inside each half.")
        if self.center_circle_radius_m >= min(self.length_m, self.width_m) / 2.0:
            raise ValueError("center_circle_radius_m must fit inside pitch half-dimensions.")
        return self


class TimingConfig(BaseModel):
    """Fixed timestep, decision cadence, and clock scaling parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick_rate_hz: int = Field(default=20, gt=0)
    player_decision_interval_ticks: int = Field(default=4, ge=1)
    tactical_review_interval_ticks: int = Field(default=20, ge=1)
    half_duration_seconds: FiniteFloat = Field(default=2700.0, gt=0.0)
    simulation_seconds_per_match_second: FiniteFloat = Field(default=1.0, gt=0.0)

    @property
    def dt_seconds(self) -> float:
        """Fixed physics step duration in seconds."""
        return 1.0 / float(self.tick_rate_hz)


class PhysicsConfig(BaseModel):
    """Physical constants, contact radii, and default player movement limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_radius_m: FiniteFloat = Field(default=0.4, gt=0.0)
    ball_radius_m: FiniteFloat = Field(default=0.11, gt=0.0)
    ball_reach_radius_m: FiniteFloat = Field(default=1.0, gt=0.0)
    ball_reach_height_m: FiniteFloat = Field(default=2.2, gt=0.0)
    first_touch_speed_limit_mps: FiniteFloat = Field(default=18.0, gt=0.0)
    goalkeeper_reach_radius_m: FiniteFloat = Field(default=1.8, gt=0.0)
    goalkeeper_reach_height_m: FiniteFloat = Field(default=2.6, gt=0.0)
    goalkeeper_catch_speed_limit_mps: FiniteFloat = Field(default=24.0, gt=0.0)
    goalkeeper_parry_speed_factor: FiniteFloat = Field(default=0.45, gt=0.0, le=1.0)
    goalkeeper_dive_recovery_ticks: int = Field(default=4, ge=0)
    deflection_restitution: FiniteFloat = Field(default=0.5, ge=0.0, le=1.0)
    self_reclaim_cooldown_ticks: int = Field(default=2, ge=0)
    ball_carry_offset_m: FiniteFloat = Field(default=0.45, ge=0.0)
    min_pass_speed_mps: FiniteFloat = Field(default=6.0, gt=0.0)
    max_pass_speed_mps: FiniteFloat = Field(default=26.0, gt=0.0)
    min_lofted_vz_mps: FiniteFloat = Field(default=4.0, ge=0.0)
    max_lofted_vz_mps: FiniteFloat = Field(default=12.0, ge=0.0)
    min_shot_speed_mps: FiniteFloat = Field(default=12.0, gt=0.0)
    max_shot_speed_mps: FiniteFloat = Field(default=34.0, gt=0.0)
    max_shot_vz_mps: FiniteFloat = Field(default=4.5, ge=0.0)
    dribble_speed_factor: FiniteFloat = Field(default=0.90, gt=0.0, le=1.0)
    gravity_mps2: FiniteFloat = Field(default=9.81, gt=0.0)
    bounce_coefficient: FiniteFloat = Field(default=0.6, ge=0.0, le=1.0)
    min_bounce_speed_mps: FiniteFloat = Field(default=0.25, ge=0.0)
    ball_ground_friction_mps2: FiniteFloat = Field(default=2.5, ge=0.0)
    ball_air_drag_per_s: FiniteFloat = Field(default=0.05, ge=0.0)
    min_stamina_speed_factor: FiniteFloat = Field(default=0.70, gt=0.0, le=1.0)
    stamina_drain_per_second: FiniteFloat = Field(default=1.5, ge=0.0)
    stamina_recovery_per_second: FiniteFloat = Field(default=0.8, ge=0.0)
    default_player_constraints: MovementConstraints = Field(
        default_factory=MovementConstraints
    )

    @model_validator(mode="after")
    def _validate_speed_ranges(self) -> "PhysicsConfig":
        if self.min_pass_speed_mps > self.max_pass_speed_mps:
            raise ValueError("min_pass_speed_mps cannot exceed max_pass_speed_mps.")
        if self.min_lofted_vz_mps > self.max_lofted_vz_mps:
            raise ValueError("min_lofted_vz_mps cannot exceed max_lofted_vz_mps.")
        if self.min_shot_speed_mps > self.max_shot_speed_mps:
            raise ValueError("min_shot_speed_mps cannot exceed max_shot_speed_mps.")
        if self.goalkeeper_reach_radius_m < self.ball_reach_radius_m:
            raise ValueError("goalkeeper_reach_radius_m cannot be smaller than ball_reach_radius_m.")
        if self.goalkeeper_reach_height_m < self.ball_reach_height_m:
            raise ValueError("goalkeeper_reach_height_m cannot be smaller than ball_reach_height_m.")
        if self.goalkeeper_catch_speed_limit_mps < self.first_touch_speed_limit_mps:
            raise ValueError("goalkeeper_catch_speed_limit_mps cannot be below first_touch_speed_limit_mps.")
        return self


class RulesConfig(BaseModel):
    """Configurable football rules for offside, fouls, cards, penalties, and substitutions (§13.9)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enable_offside: bool = True
    enable_fouls_and_cards: bool = True
    enable_penalties: bool = True
    enable_substitutions: bool = True
    offside_margin_m: FiniteFloat = Field(default=0.05, ge=0.0)
    tackle_foul_base_prob: FiniteFloat = Field(default=0.08, ge=0.0, le=1.0)
    tackle_from_behind_foul_prob: FiniteFloat = Field(default=0.28, ge=0.0, le=1.0)
    tackle_miss_ball_foul_prob: FiniteFloat = Field(default=0.42, ge=0.0, le=1.0)
    high_speed_collision_foul_mps: FiniteFloat = Field(default=9.0, gt=1.0)
    yellow_card_severity_threshold: FiniteFloat = Field(default=0.55, ge=0.0, le=1.0)
    red_card_severity_threshold: FiniteFloat = Field(default=0.92, ge=0.0, le=1.0)
    max_substitutions_per_team: int = Field(default=5, ge=0)
    auto_sub_stamina_threshold: FiniteFloat = Field(default=32.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_card_thresholds(self) -> "RulesConfig":
        if self.yellow_card_severity_threshold > self.red_card_severity_threshold:
            raise ValueError("yellow_card_severity_threshold cannot exceed red_card_severity_threshold.")
        return self


class ActionTimingConfig(BaseModel):
    """Tick counts for preparation, execution, and recovery phases of an action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preparation_ticks: int = Field(default=0, ge=0)
    execution_ticks: int = Field(default=1, ge=1)
    recovery_ticks: int = Field(default=0, ge=0)


def default_action_timings() -> dict[ActionType, ActionTimingConfig]:
    """Return baseline tick timings covering all ActionType variants."""
    return {
        ActionType.MOVE: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=0),
        ActionType.HOLD: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=0),
        ActionType.DRIBBLE: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=0),
        ActionType.PRESS: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=0),
        ActionType.INTERCEPT: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=1),
        ActionType.PASS: ActionTimingConfig(preparation_ticks=1, execution_ticks=1, recovery_ticks=2),
        ActionType.SHOOT: ActionTimingConfig(preparation_ticks=2, execution_ticks=1, recovery_ticks=3),
        ActionType.CLEAR: ActionTimingConfig(preparation_ticks=1, execution_ticks=1, recovery_ticks=2),
        ActionType.TACKLE: ActionTimingConfig(preparation_ticks=1, execution_ticks=2, recovery_ticks=4),
        ActionType.GOALKEEPER: ActionTimingConfig(preparation_ticks=0, execution_ticks=1, recovery_ticks=0),
    }


class SimulationConfig(BaseModel):
    """Versioned top-level simulation and reproducibility configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    engine_version: str = Field(default="0.1.0", min_length=1)
    schema_version: str = Field(default="1.0.0", min_length=1)
    physics_config_version: str = Field(default="1.0.0", min_length=1)
    rule_config_version: str = Field(default="1.0.0", min_length=1)
    pitch: PitchConfig = Field(default_factory=PitchConfig)
    timing: TimingConfig = Field(default_factory=TimingConfig)
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    action_timings: dict[ActionType, ActionTimingConfig] = Field(
        default_factory=default_action_timings
    )

    @model_validator(mode="after")
    def _validate_all_action_timings_present(self) -> "SimulationConfig":
        missing = set(ActionType) - set(self.action_timings.keys())
        if missing:
            missing_names = ", ".join(sorted(item.value for item in missing))
            raise ValueError(f"action_timings missing entries for: {missing_names}")
        return self


def load_simulation_config(config_path: Path | str) -> SimulationConfig:
    """Load and validate a SimulationConfig from a YAML or JSON file."""
    path = Path(config_path)
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(raw_text)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml, .yml, or .json.")
    return SimulationConfig.model_validate(payload)
