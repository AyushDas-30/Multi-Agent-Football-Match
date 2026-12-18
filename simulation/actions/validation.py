"""Validation of player action proposals against rules, possession, and targets."""

from pydantic import BaseModel, ConfigDict

from simulation.actions.role_space import is_action_allowed_for_role
from simulation.actions.schemas import (
    Action,
    ActionType,
    GoalkeeperAction,
    GoalkeeperActionKind,
    InterceptAction,
    PassAction,
    PressAction,
    TackleAction,
)
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig
from simulation.coordinates import distance_2d
from simulation.events.schemas import EventOutcome, MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerState
from simulation.world_state import MatchPlayPhase, WorldState

POSSESSION_REQUIRED_TYPES: frozenset[ActionType] = frozenset(
    {
        ActionType.PASS,
        ActionType.SHOOT,
        ActionType.DRIBBLE,
        ActionType.HOLD,
        ActionType.CLEAR,
    }
)
RESTART_KICK_TYPES: frozenset[ActionType] = frozenset(
    {ActionType.PASS, ActionType.SHOOT, ActionType.CLEAR}
)
OFF_BALL_CHALLENGE_TYPES: frozenset[ActionType] = frozenset(
    {ActionType.TACKLE, ActionType.PRESS, ActionType.INTERCEPT}
)


class ValidationResult(BaseModel):
    """Accepted player actions and logged rejections for one decision cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted_actions: dict[str, Action]
    rejected_events: tuple[MatchEvent, ...] = ()


def _is_restart_kick_action(action: Action) -> bool:
    if action.action_type in RESTART_KICK_TYPES:
        return True
    return (
        isinstance(action, GoalkeeperAction)
        and action.kind == GoalkeeperActionKind.DISTRIBUTION
    )


def _is_setup_action(action: Action) -> bool:
    if action.action_type in {ActionType.MOVE, ActionType.HOLD}:
        return True
    return (
        isinstance(action, GoalkeeperAction)
        and action.kind == GoalkeeperActionKind.POSITIONING
    )


def _check_player_and_lifecycle(
    player: PlayerState, action: Action, allow_committed_phase: bool
) -> str | None:
    if player.availability != PlayerAvailability.AVAILABLE:
        return "player_unavailable"
    if not is_action_allowed_for_role(player.role, action.action_type):
        return "action_not_allowed_for_role"
    if not allow_committed_phase and not player.action_state.can_voluntarily_cancel:
        return "player_busy_in_action"
    return None


def _check_match_phase(
    player: PlayerState, action: Action, world: WorldState, physics: PhysicsConfig
) -> str | None:
    if world.play_phase == MatchPlayPhase.FULL_TIME:
        return "match_full_time"
    if world.play_phase == MatchPlayPhase.LIVE:
        return None
    if _is_setup_action(action):
        return None
    if world.play_phase == MatchPlayPhase.STOPPAGE:
        return "match_stopped"
    if not _is_restart_kick_action(action):
        return "only_setup_or_restart_allowed"
    if world.restart is None or player.team_id != world.restart.team_id:
        return "not_restart_team"
    if world.restart.taker_id is not None and player.player_id != world.restart.taker_id:
        return "not_designated_restart_taker"
    if distance_2d(player.position, world.ball.position) > physics.ball_reach_radius_m:
        return "ball_out_of_reach"
    return None


def _check_goalkeeper_action(
    player: PlayerState,
    action: GoalkeeperAction,
    world: WorldState,
    pitch: Pitch,
) -> str | None:
    if action.kind == GoalkeeperActionKind.POSITIONING:
        if action.target_position is not None and not pitch.contains(action.target_position):
            return "target_out_of_pitch"
        return None
    if action.kind == GoalkeeperActionKind.DISTRIBUTION:
        if not world.player_has_ball(player.player_id):
            return "requires_ball_possession"
        if action.target_position is not None and not pitch.contains(action.target_position):
            return "target_out_of_pitch"
        return None
    gk_state = player.goalkeeper_state
    if gk_state is None or not gk_state.can_handle_ball:
        return "goalkeeper_cannot_handle_ball"
    if gk_state.is_diving:
        return "goalkeeper_diving_recovery"
    box = pitch.defending_penalty_area(
        world.team_side(player.team_id), world.home_attacks_positive_x
    )
    if not box.contains(player.position):
        return "goalkeeper_outside_penalty_area"
    if world.ball.possession_state not in {
        BallPossessionState.IN_FLIGHT,
        BallPossessionState.FREE,
        BallPossessionState.CONTESTED,
    }:
        return "ball_not_saveable"
    return None


def _check_possession_and_reach(
    player: PlayerState,
    action: Action,
    world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
) -> str | None:
    if world.play_phase != MatchPlayPhase.LIVE:
        return None
    if isinstance(action, GoalkeeperAction):
        return _check_goalkeeper_action(player, action, world, pitch)
    if action.action_type in POSSESSION_REQUIRED_TYPES:
        if not world.player_has_ball(player.player_id):
            return "requires_ball_possession"
        if (
            distance_2d(player.position, world.ball.position) > physics.ball_reach_radius_m
            or world.ball.height > physics.ball_reach_height_m
        ):
            return "ball_out_of_reach"
    if action.action_type in OFF_BALL_CHALLENGE_TYPES and world.player_has_ball(player.player_id):
        return "already_has_possession"
    return None


def _check_targets(
    player: PlayerState, action: Action, world: WorldState, pitch: Pitch
) -> str | None:
    if isinstance(action, PassAction):
        if not pitch.contains(action.target_position):
            return "target_out_of_pitch"
        if (
            action.target_player_id is None
            and distance_2d(world.ball.position, action.target_position) < 1e-6
        ):
            return "zero_distance_pass_target"
        if action.target_player_id is not None:
            target = world.get_player(action.target_player_id)
            if target is None or target.availability != PlayerAvailability.AVAILABLE:
                return "invalid_pass_target_player"
            if target.team_id != player.team_id or target.player_id == player.player_id:
                return "invalid_pass_target_player"
    elif isinstance(action, InterceptAction):
        if not pitch.contains(action.target_position):
            return "target_out_of_pitch"
    elif isinstance(action, GoalkeeperAction):
        if action.target_position is not None and not pitch.contains(action.target_position):
            return "target_out_of_pitch"
    elif isinstance(action, (TackleAction, PressAction)):
        target = world.get_player(action.target_player_id)
        if target is None or target.availability != PlayerAvailability.AVAILABLE:
            return "invalid_opponent_target"
        if target.team_id == player.team_id:
            return "invalid_opponent_target"
    return None


def validate_player_action(
    player: PlayerState,
    action: Action,
    world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
    allow_committed_phase: bool = False,
) -> str | None:
    """Return a rejection reason string if action is invalid, otherwise None."""
    for check_result in (
        _check_player_and_lifecycle(player, action, allow_committed_phase),
        _check_match_phase(player, action, world, physics),
        _check_possession_and_reach(player, action, world, pitch, physics),
        _check_targets(player, action, world, pitch),
    ):
        if check_result is not None:
            return check_result
    return None


def _build_rejection_event(
    world: WorldState,
    player: PlayerState | None,
    player_id: str,
    action: Action,
    reason: str,
    event_index: int,
) -> MatchEvent:
    return MatchEvent(
        event_id=f"rej_{world.tick}_{event_index}_{player_id}",
        tick=world.tick,
        match_time_seconds=world.simulation_time_seconds,
        period=world.clock.period,
        event_type=MatchEventType.ACTION_REJECTED,
        team_id=player.team_id if player is not None else None,
        player_id=player_id if player is not None else None,
        start_position=player.position if player is not None else None,
        outcome=EventOutcome.REJECTED,
        reason=reason,
        metadata={"action_type": action.action_type.value},
    )


def validate_actions(
    proposed_actions: dict[str, Action],
    world: WorldState,
    pitch: Pitch,
    physics: PhysicsConfig,
) -> ValidationResult:
    """Validate all proposed actions deterministically against world state."""
    accepted: dict[str, Action] = {}
    rejections: list[MatchEvent] = []
    restart_kick_claimed = False

    for player_id in sorted(proposed_actions.keys()):
        action = proposed_actions[player_id]
        player = world.get_player(player_id)
        if player is None:
            rejections.append(
                _build_rejection_event(world, None, player_id, action, "unknown_player", len(rejections))
            )
            continue

        reason = validate_player_action(player, action, world, pitch, physics)
        if (
            reason is None
            and world.play_phase in {MatchPlayPhase.KICK_OFF, MatchPlayPhase.RESTART}
            and _is_restart_kick_action(action)
        ):
            if restart_kick_claimed:
                reason = "conflicting_restart_kick"
            else:
                restart_kick_claimed = True

        if reason is not None:
            rejections.append(
                _build_rejection_event(world, player, player_id, action, reason, len(rejections))
            )
            continue
        accepted[player_id] = action

    return ValidationResult(accepted_actions=accepted, rejected_events=tuple(rejections))
