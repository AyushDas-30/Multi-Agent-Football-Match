"""Hysteresis-based team tactical adaptation contracts and transitions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.player_state import PlayerAvailability
from simulation.world_state import WorldState
from tactics.instructions import (
    BuildUpStyle,
    FiniteFloat,
    TacticalMode,
    TeamInstruction,
    TransitionStyle,
)

DEFAULT_HIGH_PRESS_ENTER_THRESHOLD = 0.55
DEFAULT_HIGH_PRESS_EXIT_THRESHOLD = 0.35
DEFAULT_LOW_BLOCK_ENTER_THRESHOLD = -0.55
DEFAULT_LOW_BLOCK_EXIT_THRESHOLD = -0.35
DEFAULT_MIN_HOLD_TICKS = 60


class AdaptationConfig(BaseModel):
    """Hysteresis thresholds and dwell time preventing rapid tactical switching."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    high_press_enter_threshold: FiniteFloat = Field(
        default=DEFAULT_HIGH_PRESS_ENTER_THRESHOLD, gt=0.0, le=1.0
    )
    high_press_exit_threshold: FiniteFloat = Field(
        default=DEFAULT_HIGH_PRESS_EXIT_THRESHOLD, ge=0.0, lt=1.0
    )
    low_block_enter_threshold: FiniteFloat = Field(
        default=DEFAULT_LOW_BLOCK_ENTER_THRESHOLD, ge=-1.0, lt=0.0
    )
    low_block_exit_threshold: FiniteFloat = Field(
        default=DEFAULT_LOW_BLOCK_EXIT_THRESHOLD, gt=-1.0, le=0.0
    )
    min_hold_ticks: int = Field(default=DEFAULT_MIN_HOLD_TICKS, ge=0)

    @model_validator(mode="after")
    def _validate_hysteresis_gaps(self) -> AdaptationConfig:
        if self.high_press_exit_threshold >= self.high_press_enter_threshold:
            raise ValueError(
                "high_press_exit_threshold must be strictly less than "
                "high_press_enter_threshold."
            )
        if self.low_block_exit_threshold <= self.low_block_enter_threshold:
            raise ValueError(
                "low_block_exit_threshold must be strictly greater than "
                "low_block_enter_threshold."
            )
        return self


class TacticalAdaptationState(BaseModel):
    """Mutable-by-replacement hysteresis state held by a team controller."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: TacticalMode = TacticalMode.BALANCED
    last_switch_tick: int = Field(default=0, ge=0)


_MODE_ADJUSTMENTS: dict[
    TacticalMode,
    tuple[float, float, float, float, BuildUpStyle | None, TransitionStyle | None],
] = {
    TacticalMode.BALANCED: (0.0, 0.0, 0.0, 0.0, None, None),
    TacticalMode.HIGH_PRESS: (
        0.20,
        0.25,
        0.05,
        0.15,
        BuildUpStyle.DIRECT,
        TransitionStyle.COUNTER_PRESS,
    ),
    TacticalMode.LOW_BLOCK: (
        -0.25,
        -0.25,
        -0.15,
        0.20,
        BuildUpStyle.DIRECT,
        TransitionStyle.COUNTER_ATTACK,
    ),
}


def _clamp_unit(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _team_score_diff(world: WorldState, team_id: str) -> int:
    if team_id == world.home_team_id:
        return world.home_score - world.away_score
    if team_id == world.away_team_id:
        return world.away_score - world.home_score
    raise ValueError(f"Unknown team_id: {team_id}")


def compute_tactical_urgency(
    world: WorldState,
    team_id: str,
    pitch_length_m: float = 105.0,
) -> float:
    """Compute signed team urgency in [-1, 1]; positive favors pressing, negative low block."""
    score_diff = _team_score_diff(world, team_id)
    nominal_match_seconds = max(1.0, 2.0 * world.clock.nominal_half_seconds)
    elapsed_fraction = min(1.0, world.clock.total_elapsed_seconds / nominal_match_seconds)

    # Trailing later in the match amplifies pressing urgency; leading encourages protection.
    score_pressure = _clamp_unit(-score_diff / 2.0, -1.0, 1.0) * (0.55 + 0.35 * elapsed_fraction)

    available = [
        player
        for player in world.players
        if player.team_id == team_id and player.availability == PlayerAvailability.AVAILABLE
    ]
    avg_stamina_ratio = (
        sum(player.stamina for player in available) / (100.0 * len(available))
        if available
        else 1.0
    )
    stamina_factor = (avg_stamina_ratio - 0.70) * 0.40

    direction = 1.0 if world.team_attacks_positive_x(team_id) else -1.0
    ball_advancement = (world.ball.position.x / max(1.0, pitch_length_m) - 0.5) * direction
    territory_factor = ball_advancement * 0.30

    return _clamp_unit(score_pressure + stamina_factor + territory_factor, -1.0, 1.0)


def _select_next_mode(
    current_mode: TacticalMode,
    urgency_score: float,
    config: AdaptationConfig,
) -> TacticalMode:
    # Return to BALANCED before entering the opposite extreme to prevent single-step whipsaw.
    if current_mode == TacticalMode.BALANCED:
        if urgency_score >= config.high_press_enter_threshold:
            return TacticalMode.HIGH_PRESS
        if urgency_score <= config.low_block_enter_threshold:
            return TacticalMode.LOW_BLOCK
        return TacticalMode.BALANCED
    if current_mode == TacticalMode.HIGH_PRESS:
        if urgency_score <= config.high_press_exit_threshold:
            return TacticalMode.BALANCED
        return TacticalMode.HIGH_PRESS
    if urgency_score >= config.low_block_exit_threshold:
        return TacticalMode.BALANCED
    return TacticalMode.LOW_BLOCK


def step_tactical_adaptation(
    state: TacticalAdaptationState,
    urgency_score: float,
    current_tick: int,
    config: AdaptationConfig | None = None,
) -> TacticalAdaptationState:
    """Update tactical mode using minimum hold time and distinct entry/exit thresholds."""
    active_config = config or AdaptationConfig()
    if current_tick - state.last_switch_tick < active_config.min_hold_ticks:
        return state
    next_mode = _select_next_mode(state.mode, urgency_score, active_config)
    if next_mode == state.mode:
        return state
    return TacticalAdaptationState(mode=next_mode, last_switch_tick=current_tick)


def apply_mode_to_instruction(
    baseline: TeamInstruction,
    mode: TacticalMode,
) -> TeamInstruction:
    """Derive a concrete TeamInstruction by applying tactical mode shifts to the baseline."""
    line_delta, press_delta, width_delta, compact_delta, build_up, transition = (
        _MODE_ADJUSTMENTS[mode]
    )
    return baseline.model_copy(
        update={
            "mode": mode,
            "defensive_line": _clamp_unit(baseline.defensive_line + line_delta),
            "pressing_intensity": _clamp_unit(baseline.pressing_intensity + press_delta),
            "attacking_width": _clamp_unit(baseline.attacking_width + width_delta),
            "defensive_compactness": _clamp_unit(
                baseline.defensive_compactness + compact_delta
            ),
            "build_up": build_up or baseline.build_up,
            "transition": transition or baseline.transition,
        }
    )
