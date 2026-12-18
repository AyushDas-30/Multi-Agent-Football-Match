"""Rule-based baseline policy for outfield and goalkeeper agents (Section 11.1)."""

import math

from agents.memory import AgentMemory
from agents.observations import AgentObservation, PassingLaneEstimate
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from simulation.actions.schemas import (
    Action,
    DribbleAction,
    HoldAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PassType,
    PressAction,
    ShootAction,
    ShotType,
)
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig
from simulation.coordinates import (
    Position2D,
    angle_difference,
    angle_to_target,
    attacking_frame_to_world,
    distance_2d,
    normalize_angle,
    world_to_attacking_frame,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPlayPhase
from tactics.formations import FormationSlot, get_formation_template
from tactics.instructions import BuildUpStyle, TeamInstruction
from tactics.roles import RoleAssignmentKind


def _select_slot(
    observation: AgentObservation, instruction: TeamInstruction, slot_index: int | None
) -> FormationSlot:
    template = get_formation_template(instruction.formation)
    if slot_index is not None and 0 <= slot_index < len(template.slots):
        return template.slots[slot_index]
    matching = [s for s in template.slots if s.role == observation.role]
    if matching:
        return matching[sum(ord(c) for c in observation.player_id) % len(matching)]
    return template.slots[5]


def compute_dynamic_anchor(
    observation: AgentObservation,
    instruction: TeamInstruction,
    pitch: Pitch,
    slot_index: int | None,
) -> Position2D:
    slot = _select_slot(observation, instruction, slot_index)
    base_x = slot.x_ratio * pitch.length_m
    base_y = slot.y_ratio * pitch.width_m

    # Shift formation longitudinally toward ball and defensive line setting
    ball_att_x = pitch.halfway_x
    if observation.ball is not None:
        ball_att = world_to_attacking_frame(
            observation.ball.position,
            observation.attacks_positive_x,
            pitch.length_m,
            pitch.width_m,
        )
        ball_att_x = ball_att.x

    line_shift = (instruction.defensive_line - 0.5) * 20.0
    ball_shift = (ball_att_x - pitch.halfway_x) * 0.45
    compact_x = pitch.halfway_x + (base_x - pitch.halfway_x) * (
        1.15 - 0.35 * instruction.defensive_compactness
    )
    target_x = compact_x + line_shift + ball_shift
    width_scale = 0.65 + 0.55 * instruction.attacking_width
    target_y = (pitch.width_m / 2.0) + (base_y - pitch.width_m / 2.0) * width_scale

    world_pos = attacking_frame_to_world(
        Position2D(x=target_x, y=target_y),
        observation.attacks_positive_x,
        pitch.length_m,
        pitch.width_m,
    )
    return pitch.clamp_position(world_pos, margin_m=1.0)


def move_toward(
    origin: Position2D,
    target: Position2D,
    look_at: Position2D | None = None,
    stop_radius_m: float = 0.8,
) -> MoveAction:
    dist = distance_2d(origin, target)
    if dist <= stop_radius_m:
        heading = (
            angle_to_target(origin, look_at)
            if look_at is not None and distance_2d(origin, look_at) > 1e-3
            else 0.0
        )
        return MoveAction(direction=heading, intensity=0.0)
    intensity = 1.0 if dist > 4.0 else max(0.35, dist / 4.0)
    return MoveAction(direction=angle_to_target(origin, target), intensity=intensity)


def _lane_score(
    lane: PassingLaneEstimate,
    observation: AgentObservation,
    instruction: TeamInstruction,
) -> float:
    dx = lane.target_position.x - observation.own_position.x
    forward = dx if observation.attacks_positive_x else -dx
    build_bonus = 0.0
    if instruction.build_up == BuildUpStyle.DIRECT:
        build_bonus = forward * 0.45
    elif instruction.build_up == BuildUpStyle.SHORT:
        build_bonus = -abs(lane.distance_m - 14.0) * 0.25
    stale_penalty = 8.0 if lane.is_stale else 0.0
    return (
        forward * 0.35
        + build_bonus
        - lane.interception_risk * 22.0
        - stale_penalty
    )


def _choose_pass(
    observation: AgentObservation, instruction: TeamInstruction, pitch: Pitch
) -> PassAction | None:
    if not observation.passing_lanes:
        return None
    best = max(
        observation.passing_lanes,
        key=lambda lane: _lane_score(lane, observation, instruction),
    )
    under_pressure = bool(
        observation.nearby_defenders and observation.nearby_defenders[0].distance_m < 4.0
    )
    dx = best.target_position.x - observation.own_position.x
    forward = dx if observation.attacks_positive_x else -dx
    if not under_pressure and best.interception_risk > 0.55 and forward < 3.0:
        return None
    pass_type = (
        PassType.LOFTED
        if best.distance_m > 22.0 and best.interception_risk > 0.35
        else PassType.GROUND
    )
    power = min(1.0, max(0.25, best.distance_m / 45.0))
    return PassAction(
        target_position=pitch.clamp_position(best.target_position, margin_m=0.5),
        target_player_id=best.teammate_id,
        pass_type=pass_type,
        power=power,
    )


def _should_shoot(observation: AgentObservation) -> bool:
    if observation.distance_to_goal_m > 26.0:
        return False
    for opp in observation.nearby_defenders:
        if opp.distance_m < 2.2:
            bearing = angle_to_target(observation.own_position, opp.position)
            if abs(angle_difference(observation.angle_to_goal_rad, bearing)) < 0.30:
                return observation.distance_to_goal_m <= 12.0
    return True


def _press_or_intercept_ball(
    observation: AgentObservation, target_player_id: str | None
) -> Action:
    """Press a visible ball carrier when possible, otherwise move to intercept the ball."""
    obs_ball = observation.ball
    assert obs_ball is not None
    candidate_id = target_player_id or obs_ball.owner_id
    if (
        obs_ball.possession_state == BallPossessionState.CONTROLLED
        and candidate_id is not None
        and any(opp.player_id == candidate_id for opp in observation.opponents)
    ):
        return PressAction(target_player_id=candidate_id)
    return InterceptAction(target_position=obs_ball.position)


def resolve_player_anchor(
    observation: AgentObservation,
    instruction: TeamInstruction,
    pitch: Pitch,
    slot_index: int | None,
) -> Position2D:
    """Resolve tactical anchor from role assignments or dynamic formation geometry."""
    role_instr = instruction.role_assignments.get(observation.player_id)
    if role_instr is not None:
        return role_instr.anchor_position
    return compute_dynamic_anchor(observation, instruction, pitch, slot_index)


class RuleBasedPolicy:
    """Deterministic Stage-1 baseline policy for all 22 players."""

    def __init__(
        self,
        pitch: Pitch,
        physics: PhysicsConfig,
        slot_index: int | None = None,
    ) -> None:
        self.pitch = pitch
        self.physics = physics
        self.slot_index = slot_index
        self._gk_policy = SimpleGoalkeeperPolicy()

    def _resolve_anchor(
        self, observation: AgentObservation, instruction: TeamInstruction
    ) -> Position2D:
        return resolve_player_anchor(observation, instruction, self.pitch, self.slot_index)

    def select_action(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> Action:
        """Select a valid deterministic Action from local observation and tactics."""
        del memory
        if observation.role == PlayerRole.GK:
            return self._gk_policy.decide_from_observation(
                observation, team_instruction, self.pitch, self.physics
            )
        if observation.play_phase == MatchPlayPhase.FULL_TIME:
            return HoldAction()
        if observation.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}:
            return self._decide_restart(observation, team_instruction)
        if observation.play_phase == MatchPlayPhase.STOPPAGE:
            anchor = self._resolve_anchor(observation, team_instruction)
            return move_toward(observation.own_position, anchor, self.pitch.center)
        if observation.has_ball:
            return self._decide_in_possession(observation, team_instruction)
        return self._decide_out_of_possession(observation, team_instruction)

    def _decide_restart(
        self, observation: AgentObservation, instruction: TeamInstruction
    ) -> Action:
        if observation.is_restart_taker:
            if (
                observation.play_phase == MatchPlayPhase.RESTART
                and observation.distance_to_goal_m <= 12.5
            ):
                return ShootAction(
                    direction=normalize_angle(observation.angle_to_goal_rad),
                    power=0.88,
                    shot_type=ShotType.STANDARD,
                )
            chosen = _choose_pass(observation, instruction, self.pitch)
            if chosen is not None:
                return chosen
            safe_x = (
                observation.own_position.x - 10.0
                if observation.attacks_positive_x
                else observation.own_position.x + 10.0
            )
            fallback = self.pitch.clamp_position(
                Position2D(x=safe_x, y=self.pitch.width_m / 2.0), margin_m=1.0
            )
            return PassAction(target_position=fallback, power=0.35)
        anchor = self._resolve_anchor(observation, instruction)
        return move_toward(observation.own_position, anchor, self.pitch.center)

    def _decide_in_possession(
        self, observation: AgentObservation, instruction: TeamInstruction
    ) -> Action:
        if _should_shoot(observation):
            power = min(1.0, max(0.55, 1.0 - observation.distance_to_goal_m / 45.0))
            return ShootAction(
                direction=observation.angle_to_goal_rad,
                power=power,
                shot_type=ShotType.STANDARD,
            )
        chosen_pass = _choose_pass(observation, instruction, self.pitch)
        if chosen_pass is not None:
            return chosen_pass

        dribble_dir = observation.angle_to_goal_rad
        if observation.nearby_defenders and observation.nearby_defenders[0].distance_m < 4.5:
            opp_bearing = angle_to_target(
                observation.own_position, observation.nearby_defenders[0].position
            )
            away = 0.45 if angle_difference(dribble_dir, opp_bearing) < 0.0 else -0.45
            dribble_dir = normalize_angle(dribble_dir + away)
        return DribbleAction(direction=dribble_dir, intensity=0.85)

    def _decide_out_of_possession(
        self, observation: AgentObservation, instruction: TeamInstruction
    ) -> Action:
        obs_ball = observation.ball
        anchor = self._resolve_anchor(observation, instruction)
        if obs_ball is None:
            return move_toward(observation.own_position, anchor, self.pitch.center)

        self_dist = distance_2d(observation.own_position, obs_ball.position)
        role_instr = instruction.role_assignments.get(observation.player_id)
        if role_instr is not None:
            loose_nearby = (
                not obs_ball.is_stale
                and obs_ball.possession_state in {BallPossessionState.FREE, BallPossessionState.IN_FLIGHT}
                and self_dist <= 4.0
            )
            if role_instr.assignment == RoleAssignmentKind.PRESSER or loose_nearby:
                return _press_or_intercept_ball(observation, role_instr.target_player_id)
            return move_toward(observation.own_position, anchor, obs_ball.position)

        mate_dists = [
            distance_2d(mate.position, obs_ball.position)
            for mate in observation.teammates
            if mate.role != PlayerRole.GK
        ]
        closest_to_ball = self_dist <= min(mate_dists, default=999.0) + 0.5
        press_range = 12.0 + 20.0 * instruction.pressing_intensity
        if closest_to_ball and self_dist <= press_range:
            return _press_or_intercept_ball(observation, obs_ball.owner_id)
        return move_toward(observation.own_position, anchor, obs_ball.position)
