"""Scheduled team-level tactical controller with cached instructions and hysteresis."""

from __future__ import annotations

from collections.abc import Mapping

from player_model.profiles.schemas import PlayerProfile
from simulation.config import SimulationConfig
from simulation.pitch import Pitch
from simulation.world_state import MatchPlayPhase, WorldState
from tactics.adaptation import (
    AdaptationConfig,
    TacticalAdaptationState,
    apply_mode_to_instruction,
    compute_tactical_urgency,
    step_tactical_adaptation,
)
from tactics.instructions import TeamInstruction
from tactics.roles import DEFAULT_MIN_ROLE_SPACING_M, assign_team_role_instructions


def is_tactical_review_due(tick: int, review_interval_ticks: int = 20) -> bool:
    """Return True on scheduled tactical review ticks per §13.6."""
    if review_interval_ticks < 1:
        raise ValueError("review_interval_ticks must be at least 1.")
    return tick % review_interval_ticks == 0


class BasicTacticalController:
    """Team-level tactical controller running periodic reviews with role anchors."""

    def __init__(
        self,
        team_id: str,
        baseline_instruction: TeamInstruction | None = None,
        pitch: Pitch | None = None,
        review_interval_ticks: int = 20,
        adaptation_config: AdaptationConfig | None = None,
        min_spacing_m: float = DEFAULT_MIN_ROLE_SPACING_M,
        player_profiles: Mapping[str, PlayerProfile] | None = None,
    ) -> None:
        if not team_id:
            raise ValueError("team_id must not be empty.")
        if review_interval_ticks < 1:
            raise ValueError("review_interval_ticks must be at least 1.")
        self._team_id = team_id
        self._baseline_instruction = baseline_instruction or TeamInstruction()
        self._pitch = pitch or Pitch()
        self._review_interval_ticks = review_interval_ticks
        self._adaptation_config = adaptation_config or AdaptationConfig()
        self._min_spacing_m = min_spacing_m
        self._player_profiles = dict(player_profiles) if player_profiles else None
        self._adaptation_state = TacticalAdaptationState(
            mode=self._baseline_instruction.mode,
            last_switch_tick=0,
        )
        self._last_instruction = self._baseline_instruction
        self._last_review_tick: int | None = None

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def review_interval_ticks(self) -> int:
        return self._review_interval_ticks

    @property
    def last_instruction(self) -> TeamInstruction:
        return self._last_instruction

    @property
    def last_review_tick(self) -> int | None:
        return self._last_review_tick

    @property
    def adaptation_state(self) -> TacticalAdaptationState:
        return self._adaptation_state

    def review_if_due(self, snapshot: WorldState) -> TeamInstruction:
        """Review match state on review ticks; otherwise reuse the last TeamInstruction."""
        if snapshot.play_phase == MatchPlayPhase.FULL_TIME:
            return self._last_instruction
        if (
            not is_tactical_review_due(snapshot.tick, self._review_interval_ticks)
            or self._last_review_tick == snapshot.tick
        ):
            return self._last_instruction

        urgency = compute_tactical_urgency(
            snapshot, self._team_id, pitch_length_m=self._pitch.length_m
        )
        self._adaptation_state = step_tactical_adaptation(
            self._adaptation_state,
            urgency_score=urgency,
            current_tick=snapshot.tick,
            config=self._adaptation_config,
        )
        mode_instruction = apply_mode_to_instruction(
            self._baseline_instruction, self._adaptation_state.mode
        )
        role_assignments = assign_team_role_instructions(
            world=snapshot,
            team_id=self._team_id,
            formation=mode_instruction.formation,
            defensive_line=mode_instruction.defensive_line,
            attacking_width=mode_instruction.attacking_width,
            defensive_compactness=mode_instruction.defensive_compactness,
            pitch=self._pitch,
            min_spacing_m=self._min_spacing_m,
            player_profiles=self._player_profiles,
        )
        self._last_instruction = mode_instruction.model_copy(
            update={"role_assignments": role_assignments}
        )
        self._last_review_tick = snapshot.tick
        return self._last_instruction


def create_team_controllers(
    home_team_id: str,
    away_team_id: str,
    config: SimulationConfig | None = None,
    pitch: Pitch | None = None,
    home_instruction: TeamInstruction | None = None,
    away_instruction: TeamInstruction | None = None,
    adaptation_config: AdaptationConfig | None = None,
    min_spacing_m: float = DEFAULT_MIN_ROLE_SPACING_M,
    home_profiles: Mapping[str, PlayerProfile] | None = None,
    away_profiles: Mapping[str, PlayerProfile] | None = None,
) -> dict[str, BasicTacticalController]:
    """Create the pair of scheduled tactical controllers required by §23 Step 10."""
    if home_team_id == away_team_id:
        raise ValueError("home_team_id and away_team_id must be distinct.")
    active_config = config or SimulationConfig()
    active_pitch = pitch or Pitch(config=active_config.pitch)
    review_interval = active_config.timing.tactical_review_interval_ticks
    return {
        home_team_id: BasicTacticalController(
            team_id=home_team_id,
            baseline_instruction=home_instruction,
            pitch=active_pitch,
            review_interval_ticks=review_interval,
            adaptation_config=adaptation_config,
            min_spacing_m=min_spacing_m,
            player_profiles=home_profiles,
        ),
        away_team_id: BasicTacticalController(
            team_id=away_team_id,
            baseline_instruction=away_instruction,
            pitch=active_pitch,
            review_interval_ticks=review_interval,
            adaptation_config=adaptation_config,
            min_spacing_m=min_spacing_m,
            player_profiles=away_profiles,
        ),
    }
