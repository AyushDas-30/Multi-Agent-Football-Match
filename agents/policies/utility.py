"""Player-conditioned utility AI policy for outfield agents (§9, §11.2, §11.5)."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

from agents.memory import AgentMemory
from agents.observations import AgentObservation, PassingLaneEstimate
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from agents.policies.rule_based import move_toward, resolve_player_anchor
from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.embeddings.conditioning import (
    PlayerConditioningVector,
    extract_conditioning_vector,
)
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import (
    Action,
    ClearAction,
    DribbleAction,
    HoldAction,
    InterceptAction,
    PassAction,
    PassType,
    PressAction,
    ShootAction,
    ShotType,
    TackleAction,
)
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig
from simulation.coordinates import (
    CanonicalAngle,
    FiniteFloat,
    Position2D,
    angle_difference,
    angle_to_target,
    distance_2d,
    normalize_angle,
    world_to_attacking_frame,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPlayPhase
from tactics.instructions import BuildUpStyle, TacticalMode, TeamInstruction
from tactics.roles import RoleAssignmentKind

# Role action biases: (shoot_bias, pass_bias, dribble_bias, clear_bias).
_ROLE_ACTION_PRIORS: dict[PlayerRole, tuple[float, float, float, float]] = {
    PlayerRole.GK: (0.00, 0.25, 0.00, 0.30),
    PlayerRole.CB: (-0.32, 0.08, -0.22, 0.22),
    PlayerRole.LB: (-0.20, 0.06, 0.04, 0.14),
    PlayerRole.RB: (-0.20, 0.06, 0.04, 0.14),
    PlayerRole.LWB: (-0.10, 0.06, 0.10, 0.06),
    PlayerRole.RWB: (-0.10, 0.06, 0.10, 0.06),
    PlayerRole.CDM: (-0.18, 0.12, -0.06, 0.10),
    PlayerRole.CM: (-0.04, 0.12, 0.02, 0.00),
    PlayerRole.CAM: (0.06, 0.10, 0.08, -0.10),
    PlayerRole.LM: (0.02, 0.08, 0.12, -0.05),
    PlayerRole.RM: (0.02, 0.08, 0.12, -0.05),
    PlayerRole.LW: (0.08, 0.04, 0.18, -0.12),
    PlayerRole.RW: (0.08, 0.04, 0.18, -0.12),
    PlayerRole.CF: (0.20, 0.00, 0.08, -0.16),
    PlayerRole.ST: (0.22, -0.02, 0.06, -0.18),
}

_DRIBBLE_HEADING_OFFSETS: tuple[float, ...] = (0.0, -0.45, 0.45, -0.90, 0.90)


class UtilityWeightsConfig(BaseModel):
    """Explicit configurable weights controlling player-conditioned utility scoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role_prior_weight: FiniteFloat = Field(default=1.0, ge=0.0)

    # Shooting weights
    shoot_base: FiniteFloat = 0.15
    shoot_max_range_m: FiniteFloat = Field(default=34.0, gt=1.0)
    shoot_distance_ref_m: FiniteFloat = Field(default=32.0, gt=1.0)
    shoot_distance_weight: FiniteFloat = 0.55
    shoot_angle_weight: FiniteFloat = 0.25
    shoot_blocker_penalty: FiniteFloat = 0.28
    shoot_finishing_weight: FiniteFloat = 0.45
    shoot_tendency_weight: FiniteFloat = 0.45
    shoot_risk_weight: FiniteFloat = 0.20
    shoot_trailing_bonus: FiniteFloat = 0.12

    # Passing weights
    pass_base: FiniteFloat = 0.56
    pass_progression_weight: FiniteFloat = 0.35
    pass_risk_penalty: FiniteFloat = 0.55
    pass_stale_penalty: FiniteFloat = 0.30
    pass_skill_weight: FiniteFloat = 0.35
    pass_playmaking_weight: FiniteFloat = 0.25
    pass_forward_tendency_weight: FiniteFloat = 0.30
    pass_safe_tendency_weight: FiniteFloat = 0.28
    pass_pressure_relief_weight: FiniteFloat = 0.22
    pass_direct_style_weight: FiniteFloat = 0.22
    pass_short_style_weight: FiniteFloat = 0.18
    pass_cross_weight: FiniteFloat = 0.20

    # Dribbling weights
    dribble_base: FiniteFloat = 0.10
    dribble_space_weight: FiniteFloat = 0.22
    dribble_progress_weight: FiniteFloat = 0.16
    dribble_skill_weight: FiniteFloat = 0.45
    dribble_tendency_weight: FiniteFloat = 0.45
    dribble_pace_weight: FiniteFloat = 0.18
    dribble_crowd_penalty: FiniteFloat = 0.38
    dribble_fatigue_penalty: FiniteFloat = 0.18

    # Hold & clearance weights
    hold_base: FiniteFloat = 0.18
    hold_retention_weight: FiniteFloat = 0.35
    hold_pressure_penalty: FiniteFloat = 0.48
    hold_leading_bonus: FiniteFloat = 0.15
    clear_base: FiniteFloat = 0.06
    clear_pressure_weight: FiniteFloat = 0.55
    clear_own_third_bonus: FiniteFloat = 0.35
    clear_risk_aversion_weight: FiniteFloat = 0.22

    # Defending & off-ball weights
    tackle_range_m: FiniteFloat = Field(default=2.2, gt=0.1)
    tackle_base: FiniteFloat = 0.72
    tackle_close_bonus: FiniteFloat = 0.30
    tackle_skill_weight: FiniteFloat = 0.35
    tackle_aggression_weight: FiniteFloat = 0.30
    press_base: FiniteFloat = 0.28
    press_distance_scale_m: FiniteFloat = Field(default=25.0, gt=1.0)
    press_distance_weight: FiniteFloat = 0.38
    press_tendency_weight: FiniteFloat = 0.45
    press_stamina_weight: FiniteFloat = 0.20
    press_team_intensity_weight: FiniteFloat = 0.30
    press_role_bonus: FiniteFloat = 0.38
    press_non_presser_penalty: FiniteFloat = 0.28
    press_low_block_penalty: FiniteFloat = 0.35
    intercept_base: FiniteFloat = 0.40
    intercept_loose_bonus: FiniteFloat = 0.45
    intercept_skill_weight: FiniteFloat = 0.35
    intercept_pace_weight: FiniteFloat = 0.20
    intercept_distance_scale_m: FiniteFloat = Field(default=22.0, gt=1.0)
    move_anchor_base: FiniteFloat = 0.46
    move_anchor_distance_weight: FiniteFloat = 0.26
    move_defensive_awareness_weight: FiniteFloat = 0.25
    move_hold_shape_bonus: FiniteFloat = 0.18


class ScoredActionCandidate(BaseModel):
    """Evaluated candidate action with total utility and factor attribution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Action
    utility: FiniteFloat
    factors: dict[str, FiniteFloat] = Field(default_factory=dict)


def _center(value: float) -> float:
    return value - 0.5


def _nearest_defender_dist(observation: AgentObservation) -> float:
    if not observation.nearby_defenders:
        return 999.0
    return float(observation.nearby_defenders[0].distance_m)


def _shot_angle_quality(observation: AgentObservation) -> float:
    dx = abs(observation.attacking_goal_position.x - observation.own_position.x)
    dy = abs(observation.attacking_goal_position.y - observation.own_position.y)
    return max(0.0, min(1.0, dx / max(1e-3, math.hypot(dx, dy))))


def _count_shot_blockers(observation: AgentObservation) -> int:
    blockers = 0
    for opp in observation.nearby_defenders:
        if opp.distance_m >= min(12.0, observation.distance_to_goal_m):
            continue
        bearing = angle_to_target(observation.own_position, opp.position)
        if abs(angle_difference(observation.angle_to_goal_rad, bearing)) < 0.28:
            blockers += 1
    return blockers


def _lane_forward_m(lane: PassingLaneEstimate, observation: AgentObservation) -> float:
    dx = lane.target_position.x - observation.own_position.x
    return dx if observation.attacks_positive_x else -dx


def _choose_pass_type(
    lane: PassingLaneEstimate,
    forward_m: float,
    cond: PlayerConditioningVector,
) -> PassType:
    if (
        forward_m >= 6.0
        and lane.distance_m >= 12.0
        and cond.playmaking >= 0.65
        and cond.risk_preference >= 0.45
        and lane.interception_risk <= 0.45
    ):
        return PassType.THROUGH
    if lane.distance_m > 22.0 and lane.interception_risk > 0.30:
        return PassType.LOFTED
    return PassType.GROUND


def _dribble_lane_clearance(
    observation: AgentObservation, heading: CanonicalAngle, pitch: Pitch
) -> float:
    threat = 0.0
    for opp in observation.nearby_defenders:
        if opp.distance_m > 9.0:
            continue
        ang = abs(angle_difference(heading, angle_to_target(observation.own_position, opp.position)))
        if ang < 0.55:
            threat += max(0.0, 1.0 - opp.distance_m / 9.0) * (1.0 - ang / 0.55)
    step_x = observation.own_position.x + 4.0 * math.cos(heading)
    step_y = observation.own_position.y + 4.0 * math.sin(heading)
    if step_x < 1.5 or step_x > pitch.length_m - 1.5 or step_y < 1.5 or step_y > pitch.width_m - 1.5:
        threat += 0.55
    return max(0.0, 1.0 - threat)


def _compute_clear_direction(observation: AgentObservation, pitch: Pitch) -> CanonicalAngle:
    mid_y = pitch.width_m / 2.0
    wide_offset = -0.30 if observation.own_position.y < mid_y else 0.30
    if not observation.attacks_positive_x:
        wide_offset = -wide_offset
    return normalize_angle(observation.angle_to_goal_rad + wide_offset)


def _own_opponent_scores(observation: AgentObservation) -> tuple[int, int]:
    is_home = observation.attacks_positive_x == observation.home_attacks_positive_x
    if is_home:
        return observation.home_score, observation.away_score
    return observation.away_score, observation.home_score


def _nearest_teammate_ball_dist(observation: AgentObservation, ball_pos: Position2D) -> float:
    return min(
        (
            distance_2d(mate.position, ball_pos)
            for mate in observation.teammates
            if mate.role != PlayerRole.GK
        ),
        default=999.0,
    )


def _presser_context(
    observation: AgentObservation, instruction: TeamInstruction, ball_pos: Position2D
) -> tuple[bool, bool, float]:
    role_instr = instruction.role_assignments.get(observation.player_id)
    has_assignment = role_instr is not None
    is_presser = role_instr is not None and role_instr.assignment == RoleAssignmentKind.PRESSER
    mate_dist = _nearest_teammate_ball_dist(observation, ball_pos)
    return has_assignment, is_presser, mate_dist


class UtilityPolicy:
    """Deterministic player-conditioned utility-based policy for outfield players."""

    def __init__(
        self,
        pitch: Pitch,
        physics: PhysicsConfig,
        profile: PlayerProfile | None = None,
        weights: UtilityWeightsConfig | None = None,
        slot_index: int | None = None,
        behaviour_profile: PlayerBehaviouralProfile | None = None,
        include_behaviour: bool = True,
    ) -> None:
        self.pitch = pitch
        self.physics = physics
        self.profile = profile
        self.weights = weights or UtilityWeightsConfig()
        self.slot_index = slot_index
        self.behaviour_profile = behaviour_profile
        self.include_behaviour = include_behaviour
        self._gk_policy = SimpleGoalkeeperPolicy(profile=profile)
        self._conditioning_cache: dict[PlayerRole, PlayerConditioningVector] = {}

    def conditioning_for(self, role: PlayerRole) -> PlayerConditioningVector:
        """Return cached conditioning vector mapped for this player and role."""
        cached = self._conditioning_cache.get(role)
        if cached is None:
            cached = extract_conditioning_vector(
                self.profile,
                role,
                behaviour_profile=self.behaviour_profile,
                include_behaviour=self.include_behaviour,
            )
            self._conditioning_cache[role] = cached
        return cached

    def select_action(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> Action:
        """Select highest-utility deterministic action for the current observation."""
        candidates = self.score_candidates(observation, team_instruction, memory)
        return max(candidates, key=lambda item: item.utility).action

    def score_candidates(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> tuple[ScoredActionCandidate, ...]:
        """Evaluate all legal candidate actions with transparent factor breakdowns."""
        del memory
        if observation.role == PlayerRole.GK:
            gk_action = self._gk_policy.decide_from_observation(
                observation, team_instruction, self.pitch, self.physics
            )
            return (ScoredActionCandidate(action=gk_action, utility=1.0, factors={"gk": 1.0}),)
        if observation.play_phase == MatchPlayPhase.FULL_TIME:
            return (ScoredActionCandidate(action=HoldAction(), utility=1.0, factors={"full_time": 1.0}),)
        if observation.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}:
            return self._score_restart_candidates(observation, team_instruction)
        if observation.play_phase == MatchPlayPhase.STOPPAGE:
            anchor = resolve_player_anchor(observation, team_instruction, self.pitch, self.slot_index)
            act = move_toward(observation.own_position, anchor, self.pitch.center)
            return (ScoredActionCandidate(action=act, utility=1.0, factors={"stoppage": 1.0}),)

        cond = self.conditioning_for(observation.role)
        if observation.has_ball:
            return self._score_possession_candidates(observation, team_instruction, cond)
        return self._score_defensive_candidates(observation, team_instruction, cond)

    def _score_restart_candidates(
        self, observation: AgentObservation, instruction: TeamInstruction
    ) -> tuple[ScoredActionCandidate, ...]:
        if observation.is_restart_taker:
            if (
                observation.play_phase == MatchPlayPhase.RESTART
                and observation.distance_to_goal_m <= 12.5
            ):
                pen_shot = ShootAction(
                    direction=normalize_angle(observation.angle_to_goal_rad),
                    power=0.88,
                    shot_type=ShotType.STANDARD,
                )
                return (ScoredActionCandidate(action=pen_shot, utility=1.5, factors={"penalty": 1.5}),)
            cond = self.conditioning_for(observation.role)
            passes = self._score_passes(observation, instruction, cond)
            if passes:
                return tuple(passes)
            safe_x = (
                observation.own_position.x - 10.0
                if observation.attacks_positive_x
                else observation.own_position.x + 10.0
            )
            fallback = self.pitch.clamp_position(
                Position2D(x=safe_x, y=self.pitch.width_m / 2.0), margin_m=1.0
            )
            return (
                ScoredActionCandidate(
                    action=PassAction(target_position=fallback, power=0.35),
                    utility=0.5,
                    factors={"restart_fallback": 0.5},
                ),
            )
        anchor = resolve_player_anchor(observation, instruction, self.pitch, self.slot_index)
        act = move_toward(observation.own_position, anchor, self.pitch.center)
        return (ScoredActionCandidate(action=act, utility=1.0, factors={"restart_shape": 1.0}),)

    def _score_possession_candidates(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> tuple[ScoredActionCandidate, ...]:
        candidates: list[ScoredActionCandidate] = []
        shot = self._score_shoot(observation, cond)
        if shot is not None:
            candidates.append(shot)
        candidates.extend(self._score_passes(observation, instruction, cond))
        candidates.extend(self._score_dribbles(observation, cond))
        candidates.append(self._score_hold(observation, cond))
        candidates.append(self._score_clear(observation, cond))
        return tuple(candidates)

    def _score_shoot(
        self, observation: AgentObservation, cond: PlayerConditioningVector
    ) -> ScoredActionCandidate | None:
        w = self.weights
        if observation.distance_to_goal_m > w.shoot_max_range_m:
            return None
        dist_q = max(0.0, 1.0 - observation.distance_to_goal_m / w.shoot_distance_ref_m)
        angle_q = _shot_angle_quality(observation)
        blockers = _count_shot_blockers(observation)
        priors = _ROLE_ACTION_PRIORS[observation.role]
        own_score, opp_score = _own_opponent_scores(observation)
        trailing = w.shoot_trailing_bonus if own_score < opp_score else 0.0
        factors = {
            "base": w.shoot_base,
            "distance": w.shoot_distance_weight * dist_q,
            "angle": w.shoot_angle_weight * angle_q,
            "blockers": -w.shoot_blocker_penalty * blockers,
            "finishing": w.shoot_finishing_weight * _center(cond.finishing),
            "tendency": w.shoot_tendency_weight * _center(cond.shooting_tendency),
            "risk": w.shoot_risk_weight * _center(cond.risk_preference),
            "role": w.role_prior_weight * priors[0],
            "trailing": trailing,
        }
        shot_type = ShotType.FINESSE if cond.finishing >= 0.72 and angle_q < 0.90 else ShotType.STANDARD
        power = min(1.0, max(0.55, 1.0 - observation.distance_to_goal_m / 45.0))
        action = ShootAction(
            direction=normalize_angle(observation.angle_to_goal_rad),
            power=power,
            shot_type=shot_type,
        )
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)

    def _score_passes(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> list[ScoredActionCandidate]:
        return [
            self._score_single_pass(lane, observation, instruction, cond)
            for lane in observation.passing_lanes
        ]

    def _score_single_pass(
        self,
        lane: PassingLaneEstimate,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> ScoredActionCandidate:
        w = self.weights
        forward_m = _lane_forward_m(lane, observation)
        prog_norm = max(-0.5, min(1.0, forward_m / 30.0))
        defender_dist = _nearest_defender_dist(observation)
        pressure = max(0.0, 1.0 - defender_dist / 4.5)
        risk_scale = 1.0 - 0.35 * cond.risk_preference
        priors = _ROLE_ACTION_PRIORS[observation.role]
        style_mod = 0.0
        if instruction.build_up == BuildUpStyle.DIRECT:
            style_mod = w.pass_direct_style_weight * max(0.0, prog_norm)
        elif instruction.build_up == BuildUpStyle.SHORT and lane.distance_m <= 20.0:
            style_mod = w.pass_short_style_weight * (1.0 - lane.interception_risk)
        safe_bonus = w.pass_safe_tendency_weight * _center(cond.safe_pass_tendency) if lane.interception_risk <= 0.25 else 0.0
        forward_bonus = w.pass_forward_tendency_weight * _center(cond.forward_pass_tendency) if forward_m > 2.0 else 0.0
        cross_bonus = (
            w.pass_cross_weight * cond.crossing * cond.crossing_tendency
            if abs(observation.own_position.y - self.pitch.width_m / 2.0) > 14.0
            and abs(lane.target_position.y - self.pitch.width_m / 2.0) < 10.0
            else 0.0
        )
        factors = {
            "base": w.pass_base,
            "progression": w.pass_progression_weight * prog_norm,
            "risk": -(w.pass_risk_penalty * lane.interception_risk * risk_scale),
            "stale": -w.pass_stale_penalty if lane.is_stale else 0.0,
            "passing": w.pass_skill_weight * _center(cond.passing),
            "playmaking": w.pass_playmaking_weight * _center(cond.playmaking),
            "forward_tendency": forward_bonus,
            "safe_tendency": safe_bonus,
            "pressure_relief": w.pass_pressure_relief_weight * pressure * (1.0 - lane.interception_risk),
            "style": style_mod,
            "cross": cross_bonus,
            "role": w.role_prior_weight * priors[1],
        }
        action = PassAction(
            target_position=self.pitch.clamp_position(lane.target_position, margin_m=0.5),
            target_player_id=lane.teammate_id,
            pass_type=_choose_pass_type(lane, forward_m, cond),
            power=min(1.0, max(0.25, lane.distance_m / 45.0)),
        )
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)

    def _score_dribbles(
        self, observation: AgentObservation, cond: PlayerConditioningVector
    ) -> list[ScoredActionCandidate]:
        w = self.weights
        defender_dist = _nearest_defender_dist(observation)
        crowd_pen = w.dribble_crowd_penalty * max(0.0, 1.0 - defender_dist / 3.5)
        fatigue_pen = w.dribble_fatigue_penalty * max(0.0, (40.0 - observation.stamina) / 40.0)
        priors = _ROLE_ACTION_PRIORS[observation.role]
        results: list[ScoredActionCandidate] = []
        for offset in _DRIBBLE_HEADING_OFFSETS:
            heading = normalize_angle(observation.angle_to_goal_rad + offset)
            clearance = _dribble_lane_clearance(observation, heading, self.pitch)
            goal_align = max(-0.5, math.cos(angle_difference(heading, observation.angle_to_goal_rad)))
            factors = {
                "base": w.dribble_base,
                "space": w.dribble_space_weight * clearance,
                "progress": w.dribble_progress_weight * goal_align,
                "dribbling": w.dribble_skill_weight * _center(cond.dribbling),
                "tendency": w.dribble_tendency_weight * _center(cond.dribble_tendency),
                "pace": w.dribble_pace_weight * _center(cond.pace),
                "crowd": -crowd_pen,
                "fatigue": -fatigue_pen,
                "role": w.role_prior_weight * priors[2],
            }
            intensity = min(1.0, max(0.55, 0.72 + 0.28 * cond.pace))
            results.append(
                ScoredActionCandidate(
                    action=DribbleAction(direction=heading, intensity=intensity),
                    utility=sum(factors.values()),
                    factors=factors,
                )
            )
        return results

    def _score_hold(
        self, observation: AgentObservation, cond: PlayerConditioningVector
    ) -> ScoredActionCandidate:
        w = self.weights
        defender_dist = _nearest_defender_dist(observation)
        pressure = max(0.0, 1.0 - defender_dist / 4.5)
        own_score, opp_score = _own_opponent_scores(observation)
        factors = {
            "base": w.hold_base,
            "retention": w.hold_retention_weight * _center(cond.ball_retention_tendency),
            "pressure": -w.hold_pressure_penalty * pressure,
            "leading": w.hold_leading_bonus if own_score > opp_score else 0.0,
        }
        action = HoldAction(facing_direction=normalize_angle(observation.angle_to_goal_rad))
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)

    def _score_clear(
        self, observation: AgentObservation, cond: PlayerConditioningVector
    ) -> ScoredActionCandidate:
        w = self.weights
        att_pos = world_to_attacking_frame(
            observation.own_position,
            observation.attacks_positive_x,
            self.pitch.length_m,
            self.pitch.width_m,
        )
        in_own_third = att_pos.x < (self.pitch.length_m * 0.35)
        defender_dist = _nearest_defender_dist(observation)
        pressure = max(0.0, 1.0 - defender_dist / 4.5)
        priors = _ROLE_ACTION_PRIORS[observation.role]
        factors = {
            "base": w.clear_base,
            "pressure": w.clear_pressure_weight * pressure,
            "own_third": w.clear_own_third_bonus if in_own_third else 0.0,
            "risk_aversion": w.clear_risk_aversion_weight * _center(1.0 - cond.risk_preference),
            "role": w.role_prior_weight * priors[3],
        }
        action = ClearAction(
            direction=_compute_clear_direction(observation, self.pitch),
            power=0.90,
        )
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)

    def _score_defensive_candidates(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> tuple[ScoredActionCandidate, ...]:
        candidates = [self._score_move(observation, instruction, cond)]
        if observation.ball is None:
            return tuple(candidates)
        tackle = self._score_tackle(observation, cond)
        if tackle is not None:
            candidates.append(tackle)
        press = self._score_press(observation, instruction, cond)
        if press is not None:
            candidates.append(press)
        intercept = self._score_intercept(observation, instruction, cond)
        if intercept is not None:
            candidates.append(intercept)
        return tuple(candidates)

    def _score_tackle(
        self, observation: AgentObservation, cond: PlayerConditioningVector
    ) -> ScoredActionCandidate | None:
        ball = observation.ball
        if ball is None or ball.possession_state != BallPossessionState.CONTROLLED or ball.owner_id is None:
            return None
        opp = next((p for p in observation.opponents if p.player_id == ball.owner_id), None)
        if opp is None or opp.distance_m > self.weights.tackle_range_m:
            return None
        w = self.weights
        close_bonus = w.tackle_close_bonus * max(0.0, 1.0 - opp.distance_m / w.tackle_range_m)
        factors = {
            "base": w.tackle_base,
            "tackling": w.tackle_skill_weight * _center(cond.tackling),
            "aggression": w.tackle_aggression_weight * _center(cond.defensive_aggression),
            "close": close_bonus,
        }
        action = TackleAction(target_player_id=opp.player_id, timing_tick=observation.tick)
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)

    def _score_press(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> ScoredActionCandidate | None:
        ball = observation.ball
        if ball is None or ball.possession_state != BallPossessionState.CONTROLLED or ball.owner_id is None:
            return None
        opp = next((p for p in observation.opponents if p.player_id == ball.owner_id), None)
        if opp is None:
            return None
        w = self.weights
        has_assignment, is_presser, mate_dist = _presser_context(
            observation, instruction, ball.position
        )
        non_presser_pen = (
            w.press_non_presser_penalty
            if has_assignment and not is_presser and mate_dist + 1.5 < opp.distance_m
            else 0.0
        )
        ball_att = world_to_attacking_frame(
            ball.position, observation.attacks_positive_x, self.pitch.length_m, self.pitch.width_m
        )
        low_block_pen = (
            w.press_low_block_penalty
            if instruction.mode == TacticalMode.LOW_BLOCK
            and not is_presser
            and ball_att.x > self.pitch.length_m * 0.62
            else 0.0
        )
        prox = max(0.0, 1.0 - opp.distance_m / w.press_distance_scale_m)
        factors = {
            "base": w.press_base,
            "proximity": w.press_distance_weight * prox,
            "tendency": w.press_tendency_weight * _center(cond.pressing_tendency),
            "stamina": w.press_stamina_weight * _center(observation.stamina / 100.0),
            "team_intensity": w.press_team_intensity_weight * _center(instruction.pressing_intensity),
            "role_presser": w.press_role_bonus if is_presser else -non_presser_pen,
            "low_block": -low_block_pen,
        }
        return ScoredActionCandidate(
            action=PressAction(target_player_id=opp.player_id),
            utility=sum(factors.values()),
            factors=factors,
        )

    def _score_intercept(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> ScoredActionCandidate | None:
        ball = observation.ball
        if ball is None:
            return None
        w = self.weights
        is_loose = (
            not ball.is_stale
            and ball.possession_state in {BallPossessionState.FREE, BallPossessionState.IN_FLIGHT}
        )
        dist = distance_2d(observation.own_position, ball.position)
        if not is_loose and dist > 4.5:
            return None
        _, is_presser, mate_dist = _presser_context(observation, instruction, ball.position)
        mate_pen = 0.30 if (not is_presser and mate_dist + 1.5 < dist) else 0.0
        prox = max(0.0, 1.0 - dist / w.intercept_distance_scale_m)
        lead_x = ball.position.x + ball.velocity.vx * 0.20
        lead_y = ball.position.y + ball.velocity.vy * 0.20
        target = self.pitch.clamp_position(Position2D(x=lead_x, y=lead_y), margin_m=0.5)
        factors = {
            "base": w.intercept_base,
            "loose_ball": w.intercept_loose_bonus * prox if is_loose else 0.0,
            "interception": w.intercept_skill_weight * _center(cond.interception),
            "pace": w.intercept_pace_weight * _center(cond.pace),
            "mate_closer": -mate_pen,
        }
        return ScoredActionCandidate(
            action=InterceptAction(target_position=target),
            utility=sum(factors.values()),
            factors=factors,
        )

    def _score_move(
        self,
        observation: AgentObservation,
        instruction: TeamInstruction,
        cond: PlayerConditioningVector,
    ) -> ScoredActionCandidate:
        w = self.weights
        anchor = resolve_player_anchor(observation, instruction, self.pitch, self.slot_index)
        look_at = observation.ball.position if observation.ball is not None else self.pitch.center
        anchor_dist = distance_2d(observation.own_position, anchor)
        role_instr = instruction.role_assignments.get(observation.player_id)
        shape_bonus = (
            w.move_hold_shape_bonus
            if role_instr is not None
            and role_instr.assignment
            in {RoleAssignmentKind.HOLD_SHAPE, RoleAssignmentKind.COVER, RoleAssignmentKind.SUPPORT}
            else 0.0
        )
        factors = {
            "base": w.move_anchor_base,
            "anchor_pull": w.move_anchor_distance_weight * min(1.0, anchor_dist / 20.0),
            "defensive_awareness": w.move_defensive_awareness_weight * _center(cond.defensive_awareness),
            "role_shape": shape_bonus,
        }
        action = move_toward(observation.own_position, anchor, look_at)
        return ScoredActionCandidate(action=action, utility=sum(factors.values()), factors=factors)
