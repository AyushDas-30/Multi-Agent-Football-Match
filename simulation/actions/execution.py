"""Action lifecycle progression, eligibility rechecks, and pass/shot kick execution."""

import math

from pydantic import BaseModel, ConfigDict

from simulation.actions.schemas import (
    Action,
    ActionLifecycleState,
    ActionPhase,
    ActionType,
    ClearAction,
    DribbleAction,
    GoalkeeperAction,
    GoalkeeperActionKind,
    HoldAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PassType,
    PressAction,
    ShootAction,
    ShotType,
    TackleAction,
)
from simulation.actions.validation import validate_player_action
from simulation.ball_state import ActionOrigin, BallPossessionState, BallState
from simulation.config import PhysicsConfig, SimulationConfig
from simulation.coordinates import (
    Position2D,
    angle_to_target,
    distance_2d,
    heading_to_unit_vector,
)
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.physics.goalkeeper import (
    attempt_goalkeeper_save,
    compute_distribution_velocity,
    step_goalkeeper_dive_recovery,
)
from simulation.physics.movement import MovementCommand
from simulation.physics.possession import compute_first_touch_error_m
from simulation.pitch import Pitch
from simulation.player_state import PlayerState
from simulation.world_state import MatchPlayPhase, WorldState

KICK_ACTION_TYPES: frozenset[ActionType] = frozenset(
    {ActionType.PASS, ActionType.SHOOT, ActionType.CLEAR}
)


class ActionResolutionResult(BaseModel):
    """Updated world state, emitted events, and movement commands after action resolution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    world: WorldState
    events: tuple[MatchEvent, ...] = ()
    movement_commands: dict[str, MovementCommand] = {}


def clear_pending_actions(players: tuple[PlayerState, ...]) -> tuple[PlayerState, ...]:
    """Reset all players' committed action lifecycles to IDLE (e.g., on stoppage)."""
    return tuple(
        p.model_copy(update={"action_state": ActionLifecycleState()})
        if p.action_state.is_busy
        else p
        for p in players
    )


def compute_pass_velocity(
    ball_pos: Position2D,
    action: PassAction,
    physics: PhysicsConfig,
    fallback_angle: float = 0.0,
) -> tuple[float, float, float]:
    """Compute (vx, vy, vz) in m/s for ground, through, or lofted passes."""
    dx = action.target_position.x - ball_pos.x
    dy = action.target_position.y - ball_pos.y
    dist = math.hypot(dx, dy)
    ux, uy = (dx / dist, dy / dist) if dist > 1e-9 else heading_to_unit_vector(fallback_angle)
    speed = physics.min_pass_speed_mps + action.power * (
        physics.max_pass_speed_mps - physics.min_pass_speed_mps
    )
    if action.pass_type == PassType.THROUGH:
        speed = min(physics.max_pass_speed_mps, speed * 1.05)
        return (speed * ux, speed * uy, 0.0)
    if action.pass_type == PassType.LOFTED:
        vz = physics.min_lofted_vz_mps + action.power * (
            physics.max_lofted_vz_mps - physics.min_lofted_vz_mps
        )
        return (speed * ux, speed * uy, vz)
    return (speed * ux, speed * uy, 0.0)


def compute_pass_speed_for_arrival(
    distance_m: float,
    desired_arrival_speed_mps: float,
    physics: PhysicsConfig,
) -> float:
    """Compute initial ground kick speed v0 = sqrt(vf^2 + 2*mu*d) clamped to config limits (Step 40)."""
    d = max(0.0, float(distance_m))
    vf = max(0.0, float(desired_arrival_speed_mps))
    v0 = math.sqrt(vf * vf + 2.0 * physics.ball_ground_friction_mps2 * d)
    return max(physics.min_pass_speed_mps, min(physics.max_pass_speed_mps, v0))


def compute_led_pass_target(
    ball_pos: Position2D,
    receiver_pos: Position2D,
    receiver_vel: tuple[float, float],
    *,
    pass_speed_mps: float,
    through_lead_s: float = 0.0,
) -> Position2D:
    """Iteratively lead a moving receiver (plus optional through-ball lead time) (Step 40)."""
    rvx, rvy = receiver_vel
    speed = max(1.0, float(pass_speed_mps))
    tx, ty = receiver_pos.x, receiver_pos.y
    for _ in range(4):
        dist = math.hypot(tx - ball_pos.x, ty - ball_pos.y)
        t_flight = dist / speed + max(0.0, through_lead_s)
        tx = receiver_pos.x + rvx * t_flight
        ty = receiver_pos.y + rvy * t_flight
    return Position2D(x=tx, y=ty)


def compute_shot_velocity(
    action: ShootAction, physics: PhysicsConfig
) -> tuple[float, float, float]:
    """Compute (vx, vy, vz) in m/s for a shot based on power and shot_type."""
    ux, uy = heading_to_unit_vector(action.direction)
    base_speed = physics.min_shot_speed_mps + action.power * (
        physics.max_shot_speed_mps - physics.min_shot_speed_mps
    )
    if action.shot_type == ShotType.FINESSE:
        speed = base_speed * 0.92
        vz = 1.5 + action.power * max(0.0, physics.max_shot_vz_mps - 1.5)
    elif action.shot_type == ShotType.VOLLEY:
        speed = min(physics.max_shot_speed_mps, base_speed * 1.05)
        vz = 0.8 + action.power * max(0.0, physics.max_shot_vz_mps - 1.5)
    elif action.shot_type == ShotType.HEADER:
        speed = base_speed * 0.75
        vz = 0.5 + action.power * 2.0
    else:
        speed = base_speed
        vz = 1.0 + action.power * max(0.0, physics.max_shot_vz_mps - 1.0)
    return (speed * ux, speed * uy, vz)


def compute_clear_velocity(
    action: ClearAction, physics: PhysicsConfig
) -> tuple[float, float, float]:
    """Compute (vx, vy, vz) in m/s for a defensive clearance."""
    ux, uy = heading_to_unit_vector(action.direction)
    max_clear = physics.max_shot_speed_mps * 0.9
    speed = physics.min_pass_speed_mps + action.power * max(
        0.0, max_clear - physics.min_pass_speed_mps
    )
    vz = physics.min_lofted_vz_mps + action.power * (
        physics.max_lofted_vz_mps - physics.min_lofted_vz_mps
    )
    return (speed * ux, speed * uy, vz)


def action_to_movement_command(
    action: Action,
    player: PlayerState,
    world: WorldState,
    physics: PhysicsConfig,
) -> MovementCommand | None:
    """Translate a locomotion, dribble, hold, intercept, or press action into movement."""
    if isinstance(action, MoveAction):
        return MovementCommand(direction=action.direction, intensity=action.intensity)
    if isinstance(action, DribbleAction):
        return MovementCommand(
            direction=action.direction,
            intensity=min(1.0, action.intensity * physics.dribble_speed_factor),
        )
    if isinstance(action, HoldAction):
        if action.facing_direction is not None:
            return MovementCommand(direction=action.facing_direction, intensity=0.0)
        return None
    if isinstance(action, InterceptAction):
        if distance_2d(player.position, action.target_position) > 1e-3:
            direction = angle_to_target(player.position, action.target_position)
            return MovementCommand(direction=direction, intensity=1.0)
        return None
    if isinstance(action, (PressAction, TackleAction)):
        target = world.get_player(action.target_player_id)
        if target is not None and distance_2d(player.position, target.position) > 1e-3:
            direction = angle_to_target(player.position, target.position)
            return MovementCommand(direction=direction, intensity=1.0)
        return None
    if isinstance(action, GoalkeeperAction) and action.kind in {
        GoalkeeperActionKind.POSITIONING,
        GoalkeeperActionKind.CATCH,
        GoalkeeperActionKind.PARRY,
    }:
        if action.target_position is not None and distance_2d(player.position, action.target_position) > 1e-3:
            direction = angle_to_target(player.position, action.target_position)
            return MovementCommand(direction=direction, intensity=1.0)
        if action.kind == GoalkeeperActionKind.POSITIONING and action.direction is not None:
            return MovementCommand(direction=action.direction, intensity=1.0)
        return None
    return None


def _start_or_keep_lifecycle(
    player: PlayerState,
    proposed: Action | None,
    config: SimulationConfig,
    tick: int,
) -> ActionLifecycleState:
    state = player.action_state
    if proposed is None or not state.can_voluntarily_cancel:
        return state
    if state.phase == ActionPhase.PREPARING and state.action == proposed:
        return state
    timing = config.action_timings[proposed.action_type]
    action_id = f"act_{tick}_{player.player_id}"
    if timing.preparation_ticks > 0:
        return ActionLifecycleState(
            action_id=action_id,
            phase=ActionPhase.PREPARING,
            phase_ticks_remaining=timing.preparation_ticks,
            action=proposed,
        )
    return ActionLifecycleState(
        action_id=action_id,
        phase=ActionPhase.EXECUTING,
        phase_ticks_remaining=timing.execution_ticks,
        action=proposed,
    )


def _clamp_target_to_pitch(target: Position2D, pitch: Pitch) -> Position2D:
    return Position2D(
        x=max(0.5, min(pitch.length_m - 0.5, target.x)),
        y=max(0.5, min(pitch.width_m - 0.5, target.y)),
    )


def _launch_kick_ball(
    ball: BallState,
    player: PlayerState,
    action: Action,
    action_id: str,
    world: WorldState,
    physics: PhysicsConfig,
    pitch: Pitch | None = None,
) -> BallState:
    if isinstance(action, PassAction):
        target_pos = action.target_position
        target_player = (
            world.get_player(action.target_player_id)
            if action.target_player_id is not None
            else None
        )
        if target_player is not None and distance_2d(ball.position, target_pos) < 1e-6:
            target_pos = target_player.position
        est_dist = distance_2d(ball.position, target_pos)
        base_speed = (
            compute_pass_speed_for_arrival(est_dist, physics.pass_desired_arrival_speed_mps, physics)
            if physics.use_arrival_speed_passes
            else (
                physics.min_pass_speed_mps
                + action.power * (physics.max_pass_speed_mps - physics.min_pass_speed_mps)
            )
        )
        if physics.use_led_pass_targeting and target_player is not None:
            lead_s = physics.pass_through_lead_s if action.pass_type == PassType.THROUGH else 0.0
            led_pos = compute_led_pass_target(
                ball.position,
                target_player.position,
                (target_player.vx, target_player.vy),
                pass_speed_mps=base_speed,
                through_lead_s=lead_s,
            )
            target_pos = _clamp_target_to_pitch(led_pos, pitch) if pitch is not None else led_pos
        resolved_pass = action.model_copy(update={"target_position": target_pos})
        if physics.use_arrival_speed_passes and action.pass_type != PassType.LOFTED:
            dx = target_pos.x - ball.x
            dy = target_pos.y - ball.y
            dist = math.hypot(dx, dy)
            ux, uy = (dx / dist, dy / dist) if dist > 1e-9 else heading_to_unit_vector(player.facing_angle)
            speed = compute_pass_speed_for_arrival(
                dist, physics.pass_desired_arrival_speed_mps, physics
            )
            if action.pass_type == PassType.THROUGH:
                speed = min(physics.max_pass_speed_mps, speed * 1.05)
            vx, vy, vz = (speed * ux, speed * uy, 0.0)
        else:
            vx, vy, vz = compute_pass_velocity(
                ball.position, resolved_pass, physics, player.facing_angle
            )
    elif isinstance(action, ShootAction):
        vx, vy, vz = compute_shot_velocity(action, physics)
    elif isinstance(action, ClearAction):
        vx, vy, vz = compute_clear_velocity(action, physics)
    elif isinstance(action, GoalkeeperAction) and action.kind == GoalkeeperActionKind.DISTRIBUTION:
        vx, vy, vz = compute_distribution_velocity(
            ball.position, action, physics, player.facing_angle
        )
    else:
        raise ValueError(f"Unsupported kick action {action.action_type!r}.")

    return ball.model_copy(
        update={
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "possession_state": BallPossessionState.IN_FLIGHT,
            "owner_id": None,
            "last_touch_player_id": player.player_id,
            "last_touch_team_id": player.team_id,
            "action_origin": ActionOrigin(
                action_id=action_id,
                action_type=action.action_type,
                player_id=player.player_id,
                team_id=player.team_id,
                origin_x=ball.x,
                origin_y=ball.y,
                origin_tick=world.tick,
            ),
        }
    )


def _is_kick_action(action: Action) -> bool:
    if action.action_type in KICK_ACTION_TYPES:
        return True
    return (
        isinstance(action, GoalkeeperAction)
        and action.kind == GoalkeeperActionKind.DISTRIBUTION
    )


def _kick_event(
    world: WorldState,
    player: PlayerState,
    action: Action,
    event_index: int,
) -> MatchEvent:
    event_type = (
        MatchEventType.PASS
        if isinstance(action, (PassAction, GoalkeeperAction))
        else MatchEventType.SHOT
        if isinstance(action, ShootAction)
        else MatchEventType.CLEARANCE
    )
    end_pos = action.target_position if isinstance(action, (PassAction, GoalkeeperAction)) else None
    target_id = action.target_player_id if isinstance(action, PassAction) else None
    return MatchEvent(
        event_id=f"evt_{world.tick}_{event_index}_{player.player_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=event_type,
        team_id=player.team_id,
        player_id=player.player_id,
        target_player_id=target_id,
        start_position=world.ball.position,
        end_position=end_pos,
        outcome=EventOutcome.NEUTRAL,
    )


def _restart_resumed_event(
    world: WorldState, player: PlayerState, event_index: int
) -> MatchEvent:
    event_type = (
        MatchEventType.KICK_OFF
        if world.play_phase == MatchPlayPhase.KICK_OFF
        else MatchEventType.RESTART
    )
    return MatchEvent(
        event_id=f"res_{world.tick}_{event_index}_{player.player_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=event_type,
        team_id=player.team_id,
        player_id=player.player_id,
        start_position=world.ball.position,
        outcome=EventOutcome.SUCCESS,
    )


def _advance_post_execution(
    state: ActionLifecycleState, config: SimulationConfig
) -> ActionLifecycleState:
    if state.phase == ActionPhase.PREPARING:
        rem = state.phase_ticks_remaining - 1
        if rem > 0:
            return state.model_copy(update={"phase_ticks_remaining": rem})
        assert state.action is not None
        exec_ticks = config.action_timings[state.action.action_type].execution_ticks
        return state.model_copy(
            update={"phase": ActionPhase.EXECUTING, "phase_ticks_remaining": exec_ticks}
        )
    if state.phase == ActionPhase.EXECUTING:
        rem = state.phase_ticks_remaining - 1
        if rem > 0:
            return state.model_copy(update={"phase_ticks_remaining": rem})
        assert state.action is not None
        rec_ticks = config.action_timings[state.action.action_type].recovery_ticks
        if rec_ticks > 0:
            return state.model_copy(
                update={"phase": ActionPhase.RECOVERING, "phase_ticks_remaining": rec_ticks}
            )
        return ActionLifecycleState()
    if state.phase == ActionPhase.RECOVERING:
        rem = state.phase_ticks_remaining - 1
        if rem > 0:
            return state.model_copy(update={"phase_ticks_remaining": rem})
        return ActionLifecycleState()
    return state


def _execution_rejection_event(
    world: WorldState, player: PlayerState, action: Action, reason: str, event_index: int
) -> MatchEvent:
    return MatchEvent(
        event_id=f"exec_rej_{world.tick}_{event_index}_{player.player_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=MatchEventType.ACTION_REJECTED,
        team_id=player.team_id,
        player_id=player.player_id,
        start_position=player.position,
        outcome=EventOutcome.REJECTED,
        reason=reason,
        metadata={"action_type": action.action_type.value},
    )


def _apply_kick_and_resume(
    player: PlayerState,
    state: ActionLifecycleState,
    working_world: WorldState,
    physics: PhysicsConfig,
    events: list[MatchEvent],
    pitch: Pitch | None = None,
) -> tuple[ActionLifecycleState, WorldState]:
    assert state.action is not None and state.action_id is not None
    new_ball = _launch_kick_ball(
        working_world.ball,
        player,
        state.action,
        state.action_id,
        working_world,
        physics,
        pitch=pitch,
    )
    resuming = working_world.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}
    if resuming:
        events.append(_restart_resumed_event(working_world, player, len(events)))
    events.append(_kick_event(working_world, player, state.action, len(events)))
    next_phase = MatchPlayPhase.LIVE if resuming else working_world.play_phase
    next_restart = None if resuming else working_world.restart
    updated_world = working_world.model_copy(
        update={"ball": new_ball, "play_phase": next_phase, "restart": next_restart}
    )
    return (state.model_copy(update={"kick_applied": True}), updated_world)


def _save_event(
    world: WorldState,
    goalkeeper: PlayerState,
    caught: bool,
    ball_pos: Position2D,
    event_index: int,
) -> MatchEvent:
    return MatchEvent(
        event_id=f"save_{world.tick}_{event_index}_{goalkeeper.player_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=MatchEventType.SAVE,
        team_id=goalkeeper.team_id,
        player_id=goalkeeper.player_id,
        start_position=ball_pos,
        outcome=EventOutcome.SAVED,
        metadata={"caught": caught},
    )


def _execute_goalkeeper_save(
    player: PlayerState,
    state: ActionLifecycleState,
    working_world: WorldState,
    config: SimulationConfig,
    pitch: Pitch,
    events: list[MatchEvent],
) -> tuple[PlayerState, ActionLifecycleState, WorldState]:
    assert isinstance(state.action, GoalkeeperAction)
    save_res = attempt_goalkeeper_save(
        working_world.ball,
        player,
        state.action,
        pitch.length_m,
        pitch.width_m,
        config.physics,
        config.timing.dt_seconds,
    )
    if not save_res.saved:
        return (player, state, working_world)
    events.append(
        _save_event(working_world, save_res.goalkeeper, save_res.caught, save_res.ball.position, len(events))
    )
    updated_world = working_world.model_copy(update={"ball": save_res.ball})
    return (save_res.goalkeeper, state.model_copy(update={"kick_applied": True}), updated_world)


def _process_single_player(
    player: PlayerState,
    proposed: Action | None,
    working_world: WorldState,
    config: SimulationConfig,
    pitch: Pitch,
    events: list[MatchEvent],
) -> tuple[PlayerState, WorldState, MovementCommand | None]:
    player = step_goalkeeper_dive_recovery(player)
    state = _start_or_keep_lifecycle(player, proposed, config, working_world.tick)
    cmd: MovementCommand | None = None
    if state.phase == ActionPhase.EXECUTING and state.action is not None:
        reason = validate_player_action(
            player, state.action, working_world, pitch, config.physics, allow_committed_phase=True
        )
        if reason is not None and not state.kick_applied:
            events.append(
                _execution_rejection_event(
                    working_world, player, state.action, reason, len(events)
                )
            )
            return (player.model_copy(update={"action_state": ActionLifecycleState()}), working_world, None)
        if _is_kick_action(state.action) and not state.kick_applied:
            state, working_world = _apply_kick_and_resume(
                player, state, working_world, config.physics, events, pitch=pitch
            )
        elif isinstance(state.action, GoalkeeperAction) and state.action.kind in {
            GoalkeeperActionKind.CATCH,
            GoalkeeperActionKind.PARRY,
        }:
            if not state.kick_applied:
                player, state, working_world = _execute_goalkeeper_save(
                    player, state, working_world, config, pitch, events
                )
            if not state.kick_applied:
                cmd = action_to_movement_command(
                    state.action, player, working_world, config.physics
                )
        elif not _is_kick_action(state.action):
            cmd = action_to_movement_command(
                state.action, player, working_world, config.physics
            )
    next_state = _advance_post_execution(state, config)
    return (player.model_copy(update={"action_state": next_state}), working_world, cmd)


def resolve_actions(
    validated_actions: dict[str, Action],
    world: WorldState,
    config: SimulationConfig,
    pitch: Pitch,
) -> ActionResolutionResult:
    """Advance committed action lifecycles and execute eligible actions for one tick."""
    if world.play_phase in {MatchPlayPhase.STOPPAGE, MatchPlayPhase.FULL_TIME}:
        cleared = clear_pending_actions(world.players)
        return ActionResolutionResult(
            world=world.model_copy(update={"players": cleared})
        )

    events: list[MatchEvent] = []
    commands: dict[str, MovementCommand] = {}
    working_world = world
    updated_by_id: dict[str, PlayerState] = {}

    for player in sorted(world.players, key=lambda p: p.player_id):
        updated_player, working_world, cmd = _process_single_player(
            player=player,
            proposed=validated_actions.get(player.player_id),
            working_world=working_world,
            config=config,
            pitch=pitch,
            events=events,
        )
        updated_by_id[player.player_id] = updated_player
        if cmd is not None:
            commands[player.player_id] = cmd

    ordered_players = tuple(updated_by_id[p.player_id] for p in world.players)
    final_world = working_world.model_copy(update={"players": ordered_players})
    return ActionResolutionResult(
        world=final_world, events=tuple(events), movement_commands=commands
    )
