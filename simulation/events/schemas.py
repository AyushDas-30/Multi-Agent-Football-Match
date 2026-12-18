"""Typed match event schema for simulation and analytics."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat, Position2D
from simulation.world_state import MatchPeriod

MetadataValue = str | int | float | bool | None


class MatchEventType(str, Enum):
    """Canonical event categories emitted by the engine."""

    PASS = "pass"
    SHOT = "shot"
    GOAL = "goal"
    SAVE = "save"
    TACKLE = "tackle"
    INTERCEPTION = "interception"
    DRIBBLE = "dribble"
    CLEARANCE = "clearance"
    POSSESSION_CHANGE = "possession_change"
    KICK_OFF = "kick_off"
    THROW_IN = "throw_in"
    GOAL_KICK = "goal_kick"
    CORNER_KICK = "corner_kick"
    FREE_KICK = "free_kick"
    PENALTY_KICK = "penalty_kick"
    SUBSTITUTION = "substitution"
    FOUL = "foul"
    CARD = "card"
    OFFSIDE = "offside"
    STOPPAGE = "stoppage"
    RESTART = "restart"
    PERIOD_START = "period_start"
    PERIOD_END = "period_end"
    ACTION_REJECTED = "action_rejected"


class EventOutcome(str, Enum):
    """Outcome classification for match and action events."""

    SUCCESS = "success"
    FAILED = "failed"
    GOAL = "goal"
    SAVED = "saved"
    BLOCKED = "blocked"
    OFF_TARGET = "off_target"
    REJECTED = "rejected"
    NEUTRAL = "neutral"


class MatchEvent(BaseModel):
    """Immutable event record produced by the authoritative simulation engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    tick: int = Field(ge=0)
    match_time_seconds: FiniteFloat = Field(ge=0.0)
    period: MatchPeriod
    event_type: MatchEventType
    team_id: str | None = Field(default=None, min_length=1)
    player_id: str | None = Field(default=None, min_length=1)
    target_player_id: str | None = Field(default=None, min_length=1)
    start_position: Position2D | None = None
    end_position: Position2D | None = None
    outcome: EventOutcome = EventOutcome.NEUTRAL
    related_event_ids: tuple[str, ...] = ()
    reason: str | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
