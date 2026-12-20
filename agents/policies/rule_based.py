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
        build_bonus = -abs(lane.distance_m - 12.0) * 0.35
    long_penalty = max(0.0, lane.distance_m - 26.0) * 0.30
    stale_penalty = 12.0 if lane.is_stale else 0.0
    return (
        forward * 0.40
        + build_bonus
        - lane.interception_risk * 26.0
        - long_penalty
        - stale_penalty
    )


def _best_lane(
    observation: AgentObservation, instruction: TeamInstruction
) -> PassingLaneEstimate | None:
    if not observation.passing_lanes:
        return None
    return max(
        observation.passing_lanes,
        key=lambda lane: _lane_score(lane, observation, instruction),
    )


def _is_through_ball_candidate(
    lane: PassingLaneEstimate, observation: AgentObservation, forward: float
) -> bool:
    if forward <= 6.0 or lane.distance_m > 28.0 or lane.interception_risk > 0.30:
        return False
    mate = next((t for t in observation.teammates if t.player_id == lane.teammate_id), None)
    if mate is None:
        return False
    att_vx = mate.velocity.vx if observation.attacks_positive_x else -mate.velocity.vx
    return att_vx > 1.5


def _choose_pass(
    observation: AgentObservation,
    instruction: TeamInstruction,
    pitch: Pitch,
    *,
    allow_any_risk: bool = False,
) -> PassAction | None:
    best = _best_lane(observation, instruction)
    if best is None:
        return None
    nearest_def = (
        observation.nearby_defenders[0].distance_m
        if observation.nearby_defenders
        else 99.0
    )
    under_pressure = nearest_def < 4.5
    dx = best.target_position.x - observation.own_position.x
    forward = dx if observation.attacks_positive_x else -dx
    if not allow_any_risk:
        if not under_pressure and best.distance_m < 3.5:
            return None
        risk_cap = 0.72 if under_pressure else 0.45
        if best.interception_risk > risk_cap and forward < 3.0:
            return None
        if (
            not under_pressure
            and observation.distance_to_goal_m > 16.0
            and nearest_def > 6.5
            and (forward < 6.5 or best.interception_risk > 0.30)
        ):
            # Carry into open space instead of firing an unforced low-value pass.
            return None
    if best.distance_m > 22.0 and best.interception_risk > 0.35:
        pass_type = PassType.LOFTED
    elif _is_through_ball_candidate(best, observation, forward):
        pass_type = PassType.THROUGH
    else:
        pass_type = PassType.GROUND
    power = min(1.0, max(0.25, best.distance_m / 45.0))
    return PassAction(
        target_position=pitch.clamp_position(best.target_position, margin_m=0.5),
        target_player_id=best.teammate_id,
        pass_type=pass_type,
        power=power,
    )


def _should_shoot(observation: AgentObservation) -> bool:
    nearest_def = (
        observation.nearby_defenders[0].distance_m
        if observation.nearby_defenders
        else 99.0
    )
    max_range = 27.0 if nearest_def > 4.0 else 24.0
    if observation.distance_to_goal_m > max_range:
        return False
    for opp in observation.nearby_defenders:
        if opp.distance_m < 2.0:
            bearing = angle_to_target(observation.own_position, opp.position)
            if abs(angle_difference(observation.angle_to_goal_rad, bearing)) < 0.28:
                return observation.distance_to_goal_m <= 12.0
    return True


def _lead_ball_target(observation: AgentObservation, pitch: Pitch) -> Position2D:
    obs_ball = observation.ball
    assert obs_ball is not None
    if obs_ball.possession_state not in {BallPossessionState.FREE, BallPossessionState.IN_FLIGHT}:
        return obs_ball.position
    dist = distance_2d(observation.own_position, obs_ball.position)
    speed = math.hypot(obs_ball.velocity.vx, obs_ball.velocity.vy)
    if speed < 0.5:
        return obs_ball.position
    lead_s = min(0.65, dist / 14.0)
    led = Position2D(
        x=obs_ball.position.x + obs_ball.velocity.vx * lead_s,
        y=obs_ball.position.y + obs_ball.velocity.vy * lead_s,
    )
    return pitch.clamp_position(led, margin_m=0.5)


def _press_or_intercept_ball(
    observation: AgentObservation, target_player_id: str | None, pitch: Pitch
) -> Action:
    """Press a visible ball carrier when possible, otherwise lead-intercept the ball."""
    obs_ball = observation.ball
    assert obs_ball is not None
    candidate_id = target_player_id or obs_ball.owner_id
    if (
        obs_ball.possession_state == BallPossessionState.CONTROLLED
        and candidate_id is not None
        and any(opp.player_id == candidate_id for opp in observation.opponents)
    ):
        return PressAction(target_player_id=candidate_id)
    return InterceptAction(target_position=_lead_ball_target(observation, pitch))


def _adjust_offball_anchor(
    observation: AgentObservation,
    anchor: Position2D,
    assignment: RoleAssignmentKind,
    team_has_ball: bool,
    pitch: Pitch,
) -> Position2D:
    if team_has_ball and assignment == RoleAssignmentKind.SUPPORT:
        shift_x = 5.0 if observation.attacks_positive_x else -5.0
        target = Position2D(x=anchor.x + shift_x, y=anchor.y)
        close_opp = next(
            (opp for opp in observation.opponents if distance_2d(opp.position, target) < 4.5),
            None,
        )
        if close_opp is not None:
            away_y = 3.5 if target.y >= close_opp.position.y else -3.5
            target = Position2D(x=target.x, y=target.y + away_y)
        return pitch.clamp_position(target, margin_m=1.5)
    if not team_has_ball and assignment == RoleAssignmentKind.COVER:
        threat = min(
            observation.opponents,
            key=lambda opp: distance_2d(opp.position, anchor),
            default=None,
        )
        if threat is not None and distance_2d(threat.position, anchor) <= 9.0:
            goal = observation.own_goal_position
            mark_x = 0.72 * threat.position.x + 0.28 * goal.x
            mark_y = 0.72 * threat.position.y + 0.28 * goal.y
            dx, dy = mark_x - anchor.x, mark_y - anchor.y
            dist = math.hypot(dx, dy)
            if dist > 4.0:
                mark_x = anchor.x + (dx / dist) * 4.0
                mark_y = anchor.y + (dy / dist) * 4.0
            return pitch.clamp_position(Position2D(x=mark_x, y=mark_y), margin_m=1.5)
    return anchor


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
            chosen = _choose_pass(observation, instruction, self.pitch, allow_any_risk=True)
            if chosen is not None:
                return chosen
            own_half_angle = math.pi if observation.attacks_positive_x else 0.0
            if (
                observation.play_phase == MatchPlayPhase.KICK_OFF
                and abs(angle_difference(observation.facing_angle, own_half_angle)) > 0.5
            ):
                # Turn toward own half so sight-cone filtered kickoff takers spot teammates.
                return HoldAction(facing_direction=own_half_angle)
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
        mate_ids = {mate.player_id for mate in observation.teammates}
        team_has_ball = obs_ball.owner_id in mate_ids
        mate_dists = [
            distance_2d(mate.position, obs_ball.position)
            for mate in observation.teammates
            if mate.role != PlayerRole.GK
        ]
        closest_to_ball = self_dist <= min(mate_dists, default=999.0) + 0.5
        role_instr = instruction.role_assignments.get(observation.player_id)
        if role_instr is not None:
            loose_ball = (
                not obs_ball.is_stale
                and obs_ball.possession_state
                in {BallPossessionState.FREE, BallPossessionState.IN_FLIGHT}
                and self_dist <= 10.5
                and closest_to_ball
            )
            if role_instr.assignment == RoleAssignmentKind.PRESSER or loose_ball:
                return _press_or_intercept_ball(
                    observation, role_instr.target_player_id, self.pitch
                )
            active_anchor = _adjust_offball_anchor(
                observation, anchor, role_instr.assignment, team_has_ball, self.pitch
            )
            return move_toward(observation.own_position, active_anchor, obs_ball.position)

        press_range = 12.0 + 20.0 * instruction.pressing_intensity
        if closest_to_ball and self_dist <= press_range:
            return _press_or_intercept_ball(observation, obs_ball.owner_id, self.pitch)
        return move_toward(observation.own_position, anchor, obs_ball.position)
