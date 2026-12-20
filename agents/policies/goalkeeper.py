"""Baseline deterministic goalkeeper policy (Section 14 & Section 23 Step 7)."""

import math

from agents.observations import AgentObservation, ObservedBall, PassingLaneEstimate
from player_model.embeddings.conditioning import (
    PlayerConditioningVector,
    extract_conditioning_vector,
)
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import Action, GoalkeeperAction, GoalkeeperActionKind
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, TeamSide, distance_2d
from simulation.pitch import GoalMouth, Pitch, PitchBox
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import MatchPlayPhase, WorldState
from tactics.instructions import BuildUpStyle, TeamInstruction


def _clamp_box(pos: Position2D, box: PitchBox, margin_m: float = 0.0) -> Position2D:
    return Position2D(
        x=min(max(pos.x, box.x_min + margin_m), box.x_max - margin_m),
        y=min(max(pos.y, box.y_min + margin_m), box.y_max - margin_m),
    )


def _distribution_target(
    gk: PlayerState, world: WorldState, pitch: Pitch
) -> tuple[Position2D, float]:
    teammates = [
        p
        for p in world.players_for_team(gk.team_id)
        if p.player_id != gk.player_id and p.availability == PlayerAvailability.AVAILABLE
    ]
    opponents = [
        p
        for p in world.players
        if p.team_id != gk.team_id and p.availability == PlayerAvailability.AVAILABLE
    ]
    if not teammates:
        target = Position2D(x=pitch.halfway_x, y=pitch.width_m * 0.8)
        return (target, 0.8)

    attacks_pos = world.team_attacks_positive_x(gk.team_id)
    best_teammate = teammates[0]
    best_score = -1e9
    for mate in teammates:
        pass_dist = distance_2d(gk.position, mate.position)
        opp_clear = min((distance_2d(mate.position, opp.position) for opp in opponents), default=30.0)
        forward_gain = (mate.x - gk.x) if attacks_pos else (gk.x - mate.x)
        dist_penalty = 0.0 if 12.0 <= pass_dist <= 50.0 else -10.0
        score = opp_clear * 2.0 + forward_gain * 0.25 + dist_penalty
        if score > best_score:
            best_score = score
            best_teammate = mate

    dist = distance_2d(gk.position, best_teammate.position)
    power = min(0.9, max(0.3, dist / 55.0))
    return (best_teammate.position, power)


def _shot_intercept_point(
    ball: BallState,
    gk: PlayerState,
    goal: GoalMouth,
    box: PitchBox,
    pitch: Pitch,
) -> tuple[Position2D, float] | None:
    if ball.possession_state not in {
        BallPossessionState.IN_FLIGHT,
        BallPossessionState.FREE,
        BallPossessionState.CONTESTED,
    }:
        return None
    vx, vy = ball.vx, ball.vy
    speed = math.hypot(vx, vy)
    if speed < 2.0:
        return None
    # Check velocity points toward defending goal line
    to_goal_x = goal.goal_line_x - ball.x
    if vx * to_goal_x <= 0.0:
        return None
    t_goal = to_goal_x / vx
    if t_goal > 1.8:
        return None
    y_at_goal = ball.y + vy * t_goal
    if not (goal.y_min - 2.5 <= y_at_goal <= goal.y_max + 2.5):
        return None

    # Closest point on shot ray to goalkeeper, clamped inside penalty area
    t_closest = ((gk.x - ball.x) * vx + (gk.y - ball.y) * vy) / (speed * speed)
    t_clamped = min(max(t_closest, 0.0), t_goal)
    raw = Position2D(x=ball.x + vx * t_clamped, y=ball.y + vy * t_clamped)
    intercept = _clamp_box(pitch.clamp_position(raw, margin_m=0.4), box, margin_m=0.4)
    return (intercept, t_clamped)


def _safe_parry_direction(
    ball: BallState, goal: GoalMouth, pitch: Pitch
) -> float:
    push_x = 1.0 if goal.goal_line_x < pitch.halfway_x else -1.0
    push_y = 1.0 if ball.y >= pitch.width_m / 2.0 else -1.0
    return math.atan2(push_y * 1.2, push_x * 0.6)


def _angle_bisector_position(
    ball: BallState, goal: GoalMouth, goal_area: PitchBox, pitch: Pitch
) -> Position2D:
    dx = ball.x - goal.goal_line_x
    dy = ball.y - goal.center.y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        standoff_x = 1.8 if goal.goal_line_x < pitch.halfway_x else -1.8
        return Position2D(x=goal.goal_line_x + standoff_x, y=goal.center.y)
    standoff = min(4.5, max(1.8, dist * 0.08))
    raw = Position2D(
        x=goal.goal_line_x + (dx / dist) * standoff,
        y=goal.center.y + (dy / dist) * standoff,
    )
    clamped_y = min(max(raw.y, goal.y_min), goal.y_max)
    return _clamp_box(Position2D(x=raw.x, y=clamped_y), goal_area, margin_m=0.2)


def _is_one_on_one(
    observation: AgentObservation, obs_ball: ObservedBall, goal: GoalMouth
) -> bool:
    if obs_ball.possession_state != BallPossessionState.CONTROLLED or obs_ball.owner_id is None:
        return False
    if not any(opp.player_id == obs_ball.owner_id for opp in observation.opponents):
        return False
    ball_goal_dist = distance_2d(obs_ball.position, goal.center)
    if ball_goal_dist > 22.0:
        return False
    return not any(
        mate.role != PlayerRole.GK and distance_2d(mate.position, goal.center) < ball_goal_dist - 1.5
        for mate in observation.teammates
    )


def _tactical_gk_position(
    observation: AgentObservation,
    obs_ball: ObservedBall,
    goal: GoalMouth,
    penalty_box: PitchBox,
    goal_area: PitchBox,
    instruction: TeamInstruction,
    sweeper_tendency: float,
    pitch: Pitch,
) -> Position2D:
    dx = obs_ball.position.x - goal.goal_line_x
    dy = obs_ball.position.y - goal.center.y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        standoff_x = 2.5 if goal.goal_line_x < pitch.halfway_x else -2.5
        return Position2D(x=goal.goal_line_x + standoff_x, y=goal.center.y)
    if _is_one_on_one(observation, obs_ball, goal):
        standoff = min(6.5, max(2.2, dist * 0.28))
        bound_box = penalty_box
    elif dist > 38.0:
        # Step up off the goal line in build-up / high-line phases to sweep behind defenders.
        line_bonus = (instruction.defensive_line - 0.5) * 6.0
        attr_bonus = (sweeper_tendency - 0.5) * 4.0
        standoff = min(13.5, max(2.8, 2.5 + (dist - 18.0) * 0.12 + line_bonus + attr_bonus))
        bound_box = penalty_box
    else:
        standoff = min(5.0, max(1.8, dist * 0.10 + (instruction.defensive_line - 0.5) * 2.0))
        bound_box = goal_area
    raw = Position2D(
        x=goal.goal_line_x + (dx / dist) * standoff,
        y=goal.center.y + (dy / dist) * standoff,
    )
    clamped_y = min(max(raw.y, goal.y_min - 1.5), goal.y_max + 1.5)
    return _clamp_box(Position2D(x=raw.x, y=clamped_y), bound_box, margin_m=0.25)


def _gk_lane_score(
    lane: PassingLaneEstimate,
    observation: AgentObservation,
    instruction: TeamInstruction,
    distribution_skill: float,
) -> float:
    dx = lane.target_position.x - observation.own_position.x
    forward = dx if observation.attacks_positive_x else -dx
    if instruction.build_up == BuildUpStyle.SHORT:
        dist_score = -abs(lane.distance_m - 16.0) * 0.35
    elif instruction.build_up == BuildUpStyle.DIRECT:
        dist_score = forward * (0.40 + 0.25 * distribution_skill)
    else:
        dist_score = forward * (0.20 + 0.15 * distribution_skill)
        if lane.distance_m < 10.0 or lane.distance_m > 52.0:
            dist_score -= 6.0
    stale_pen = 10.0 if lane.is_stale else 0.0
    return dist_score - lane.interception_risk * 28.0 - stale_pen


class SimpleGoalkeeperPolicy:
    """Deterministic goalkeeper policy with tactical sweeping, 1v1s, saves, and distribution."""

    def __init__(self, profile: PlayerProfile | None = None) -> None:
        self._conditioning: PlayerConditioningVector | None = (
            extract_conditioning_vector(profile, PlayerRole.GK) if profile is not None else None
        )

    def _sweeper_tendency(self) -> float:
        if self._conditioning is None:
            return 0.5
        val = (
            0.5
            + 0.5 * (self._conditioning.defensive_awareness - 0.5)
            + 0.35 * (self._conditioning.pace - 0.5)
        )
        return min(0.9, max(0.2, val))

    def _distribution_skill(self) -> float:
        return self._conditioning.passing if self._conditioning is not None else 0.5

    def decide(
        self,
        player: PlayerState,
        world: WorldState,
        pitch: Pitch,
        physics: PhysicsConfig,
    ) -> Action:
        """Select a GoalkeeperAction for the current world snapshot."""
        side = world.team_side(player.team_id)
        defending_goal = pitch.defending_goal(side, world.home_attacks_positive_x)
        penalty_box = pitch.defending_penalty_area(side, world.home_attacks_positive_x)
        goal_area = pitch.defending_goal_area(side, world.home_attacks_positive_x)

        if world.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}:
            return self._decide_restart(player, world, defending_goal, goal_area, pitch)
        if world.player_has_ball(player.player_id):
            target, power = _distribution_target(player, world, pitch)
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.DISTRIBUTION, target_position=target, power=power
            )

        threat_action = self._decide_shot_response(
            player, world, defending_goal, penalty_box, pitch, physics
        )
        if threat_action is not None:
            return threat_action

        sweeper_action = self._decide_sweeper(player, world, penalty_box, physics)
        if sweeper_action is not None:
            return sweeper_action

        return GoalkeeperAction(
            kind=GoalkeeperActionKind.POSITIONING,
            target_position=_angle_bisector_position(
                world.ball, defending_goal, goal_area, pitch
            ),
        )

    def _decide_restart(
        self,
        player: PlayerState,
        world: WorldState,
        defending_goal: GoalMouth,
        goal_area: PitchBox,
        pitch: Pitch,
    ) -> Action:
        if (
            world.restart is not None
            and world.restart.team_id == player.team_id
            and world.restart.taker_id == player.player_id
        ):
            target, power = _distribution_target(player, world, pitch)
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.DISTRIBUTION, target_position=target, power=power
            )
        return GoalkeeperAction(
            kind=GoalkeeperActionKind.POSITIONING,
            target_position=_angle_bisector_position(
                world.ball, defending_goal, goal_area, pitch
            ),
        )

    def _decide_shot_response(
        self,
        player: PlayerState,
        world: WorldState,
        defending_goal: GoalMouth,
        penalty_box: PitchBox,
        pitch: Pitch,
        physics: PhysicsConfig,
    ) -> Action | None:
        threat = _shot_intercept_point(
            world.ball, player, defending_goal, penalty_box, pitch
        )
        if threat is None:
            return None
        intercept_pos, arrival_s = threat
        ball_dist = distance_2d(player.position, world.ball.position)
        if ball_dist <= physics.goalkeeper_reach_radius_m * 1.4 or arrival_s <= 0.25:
            ball_speed = math.sqrt(
                world.ball.vx**2 + world.ball.vy**2 + world.ball.vz**2
            )
            if ball_speed <= physics.goalkeeper_catch_speed_limit_mps:
                return GoalkeeperAction(
                    kind=GoalkeeperActionKind.CATCH, target_position=intercept_pos
                )
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.PARRY,
                target_position=intercept_pos,
                direction=_safe_parry_direction(world.ball, defending_goal, pitch),
            )
        return GoalkeeperAction(
            kind=GoalkeeperActionKind.POSITIONING, target_position=intercept_pos
        )

    def _decide_sweeper(
        self,
        player: PlayerState,
        world: WorldState,
        penalty_box: PitchBox,
        physics: PhysicsConfig,
    ) -> Action | None:
        if world.ball.possession_state not in {
            BallPossessionState.FREE,
            BallPossessionState.IN_FLIGHT,
        }:
            return None
        if not penalty_box.contains(world.ball.position):
            return None
        gk_dist = distance_2d(player.position, world.ball.position)
        opponents = [
            p
            for p in world.players
            if p.team_id != player.team_id and p.availability == PlayerAvailability.AVAILABLE
        ]
        min_opp = min(
            (distance_2d(p.position, world.ball.position) for p in opponents), default=99.0
        )
        if min_opp <= gk_dist + 1.0:
            return None
        kind = (
            GoalkeeperActionKind.CATCH
            if gk_dist <= physics.goalkeeper_reach_radius_m
            else GoalkeeperActionKind.POSITIONING
        )
        return GoalkeeperAction(kind=kind, target_position=world.ball.position)

    def decide_from_observation(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        pitch: Pitch,
        physics: PhysicsConfig,
    ) -> Action:
        """Select a GoalkeeperAction from filtered observation, tactics, and attributes."""
        side = (
            TeamSide.HOME
            if observation.attacks_positive_x == observation.home_attacks_positive_x
            else TeamSide.AWAY
        )
        defending_goal = pitch.defending_goal(side, observation.home_attacks_positive_x)
        penalty_box = pitch.defending_penalty_area(side, observation.home_attacks_positive_x)
        goal_area = pitch.defending_goal_area(side, observation.home_attacks_positive_x)

        standoff = 2.0 + 2.5 * team_instruction.defensive_line
        base_x = (
            defending_goal.goal_line_x + standoff
            if defending_goal.goal_line_x < pitch.halfway_x
            else defending_goal.goal_line_x - standoff
        )
        base_pos = Position2D(x=base_x, y=defending_goal.center.y)

        if observation.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}:
            if observation.is_restart_taker:
                return self._obs_distribution(observation, team_instruction, pitch)
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.POSITIONING, target_position=base_pos
            )
        if observation.has_ball:
            return self._obs_distribution(observation, team_instruction, pitch)
        obs_ball = observation.ball
        if obs_ball is None:
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.POSITIONING, target_position=base_pos
            )
        return self._obs_defend_ball(
            observation,
            obs_ball,
            defending_goal,
            penalty_box,
            goal_area,
            team_instruction,
            pitch,
            physics,
        )

    def _obs_defend_ball(
        self,
        observation: AgentObservation,
        obs_ball: ObservedBall,
        defending_goal: GoalMouth,
        penalty_box: PitchBox,
        goal_area: PitchBox,
        team_instruction: TeamInstruction,
        pitch: Pitch,
        physics: PhysicsConfig,
    ) -> GoalkeeperAction:
        ball_proxy = BallState(
            x=obs_ball.position.x,
            y=obs_ball.position.y,
            height=obs_ball.height,
            vx=obs_ball.velocity.vx,
            vy=obs_ball.velocity.vy,
            possession_state=obs_ball.possession_state,
            owner_id=obs_ball.owner_id,
        )
        gk_proxy = PlayerState(
            player_id=observation.player_id,
            team_id=observation.team_id,
            role=observation.role,
            x=observation.own_position.x,
            y=observation.own_position.y,
        )
        threat = _shot_intercept_point(ball_proxy, gk_proxy, defending_goal, penalty_box, pitch)
        if threat is not None:
            intercept_pos, arrival_s = threat
            ball_dist = distance_2d(observation.own_position, obs_ball.position)
            if ball_dist <= physics.goalkeeper_reach_radius_m * 1.4 or arrival_s <= 0.25:
                speed = math.hypot(obs_ball.velocity.vx, obs_ball.velocity.vy)
                if speed <= physics.goalkeeper_catch_speed_limit_mps:
                    return GoalkeeperAction(kind=GoalkeeperActionKind.CATCH, target_position=intercept_pos)
                return GoalkeeperAction(
                    kind=GoalkeeperActionKind.PARRY,
                    target_position=intercept_pos,
                    direction=_safe_parry_direction(ball_proxy, defending_goal, pitch),
                )
            return GoalkeeperAction(kind=GoalkeeperActionKind.POSITIONING, target_position=intercept_pos)

        if self._obs_sweeper_ready(observation, obs_ball, penalty_box, goal_area):
            gk_dist = distance_2d(observation.own_position, obs_ball.position)
            kind = (
                GoalkeeperActionKind.CATCH
                if gk_dist <= physics.goalkeeper_reach_radius_m
                else GoalkeeperActionKind.POSITIONING
            )
            return GoalkeeperAction(kind=kind, target_position=obs_ball.position)

        return GoalkeeperAction(
            kind=GoalkeeperActionKind.POSITIONING,
            target_position=_tactical_gk_position(
                observation,
                obs_ball,
                defending_goal,
                penalty_box,
                goal_area,
                team_instruction,
                self._sweeper_tendency(),
                pitch,
            ),
        )

    def _obs_distribution(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        pitch: Pitch,
    ) -> GoalkeeperAction:
        if not observation.passing_lanes:
            fallback = Position2D(x=pitch.halfway_x, y=pitch.width_m * 0.8)
            return GoalkeeperAction(
                kind=GoalkeeperActionKind.DISTRIBUTION, target_position=fallback, power=0.72
            )
        dist_skill = self._distribution_skill()
        best_lane = max(
            observation.passing_lanes,
            key=lambda lane: _gk_lane_score(lane, observation, team_instruction, dist_skill),
        )
        raw_power = best_lane.distance_m / 58.0
        power = min(0.60, max(0.28, raw_power)) if best_lane.distance_m <= 26.0 else min(0.85, max(0.45, raw_power))
        return GoalkeeperAction(
            kind=GoalkeeperActionKind.DISTRIBUTION,
            target_position=best_lane.target_position,
            power=power,
        )

    def _obs_sweeper_ready(
        self,
        observation: AgentObservation,
        obs_ball: ObservedBall,
        penalty_box: PitchBox,
        goal_area: PitchBox,
    ) -> bool:
        if obs_ball.is_stale or obs_ball.possession_state not in {
            BallPossessionState.FREE,
            BallPossessionState.IN_FLIGHT,
        }:
            return False
        if not penalty_box.contains(obs_ball.position):
            return False
        gk_dist = distance_2d(observation.own_position, obs_ball.position)
        min_opp = min(
            (distance_2d(opp.position, obs_ball.position) for opp in observation.opponents),
            default=99.0,
        )
        if goal_area.contains(obs_ball.position):
            return min_opp > gk_dist + 0.3
        margin = 1.2 - 0.6 * self._sweeper_tendency()
        return min_opp > gk_dist + margin
