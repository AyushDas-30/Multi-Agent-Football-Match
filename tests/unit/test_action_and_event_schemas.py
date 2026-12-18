"""Unit tests for typed actions, action space, lifecycle, and match events."""

from pydantic import TypeAdapter, ValidationError
import pytest

from agents.action_space import allowed_action_types, is_action_allowed_for_role
from simulation.actions import (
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
from simulation.coordinates import Position2D
from simulation.events import EventOutcome, MatchEvent, MatchEventType
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPeriod


def test_action_discriminated_union_and_bounds() -> None:
    adapter = TypeAdapter(Action)
    actions = [
        MoveAction(direction=0.5, intensity=0.8),
        PassAction(
            target_position=Position2D(x=60.0, y=30.0),
            target_player_id="home_10",
            pass_type=PassType.THROUGH,
            power=0.75,
        ),
        ShootAction(direction=0.1, power=0.9, shot_type=ShotType.FINESSE),
        DribbleAction(direction=-0.4, intensity=0.6),
        TackleAction(target_player_id="away_9", timing_tick=12),
        InterceptAction(target_position=Position2D(x=48.0, y=34.0)),
        PressAction(target_player_id="away_4"),
        HoldAction(facing_direction=0.0),
        ClearAction(direction=1.2, power=1.0),
        GoalkeeperAction(
            kind=GoalkeeperActionKind.DISTRIBUTION,
            target_position=Position2D(x=35.0, y=50.0),
            power=0.7,
        ),
    ]
    for action in actions:
        rehydrated = adapter.validate_json(action.model_dump_json())
        assert rehydrated == action

    with pytest.raises(ValidationError):
        PassAction(target_position=Position2D(x=10.0, y=10.0), power=0.0)
    with pytest.raises(ValidationError):
        MoveAction(direction=0.0, intensity=1.2)


def test_action_lifecycle_state_and_role_action_space() -> None:
    idle = ActionLifecycleState()
    assert idle.is_busy is False
    assert idle.can_voluntarily_cancel is True

    preparing = ActionLifecycleState(
        action_id="a1",
        phase=ActionPhase.PREPARING,
        phase_ticks_remaining=1,
        action=ShootAction(direction=0.0, power=0.8),
    )
    assert preparing.is_busy is True
    assert preparing.can_voluntarily_cancel is True

    executing = preparing.model_copy(update={"phase": ActionPhase.EXECUTING, "kick_applied": True})
    assert executing.can_voluntarily_cancel is False

    with pytest.raises(ValidationError):
        ActionLifecycleState(phase=ActionPhase.IDLE, action_id="bad")
    with pytest.raises(ValidationError):
        ActionLifecycleState(phase=ActionPhase.EXECUTING, action_id="a2", action=None)

    assert is_action_allowed_for_role(PlayerRole.GK, ActionType.GOALKEEPER) is True
    assert is_action_allowed_for_role(PlayerRole.GK, ActionType.SHOOT) is False
    assert is_action_allowed_for_role(PlayerRole.ST, ActionType.SHOOT) is True
    assert is_action_allowed_for_role(PlayerRole.ST, ActionType.GOALKEEPER) is False
    assert ActionType.PASS in allowed_action_types(PlayerRole.CM)


def test_match_event_validation_and_serialization() -> None:
    event = MatchEvent(
        event_id="evt_001",
        tick=45,
        match_time_seconds=2.25,
        period=MatchPeriod.FIRST_HALF,
        event_type=MatchEventType.PASS,
        team_id="home",
        player_id="home_7",
        target_player_id="home_9",
        start_position=Position2D(x=40.0, y=30.0),
        end_position=Position2D(x=55.0, y=35.0),
        outcome=EventOutcome.SUCCESS,
        related_event_ids=("evt_000",),
        metadata={"pass_type": "ground", "distance_m": 15.81},
    )
    rehydrated = MatchEvent.model_validate_json(event.model_dump_json())
    assert rehydrated == event

    with pytest.raises(ValidationError):
        MatchEvent(
            event_id="evt_bad",
            tick=-1,
            match_time_seconds=0.0,
            period=MatchPeriod.FIRST_HALF,
            event_type=MatchEventType.GOAL,
        )
