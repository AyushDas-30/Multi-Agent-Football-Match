"""Typed player action schemas and action-lifecycle state."""

from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.coordinates import CanonicalAngle, FiniteFloat, Position2D


class ActionType(str, Enum):
    """Supported player action types from the Section 9.4 action space."""

    MOVE = "move"
    PASS = "pass"
    SHOOT = "shoot"
    DRIBBLE = "dribble"
    TACKLE = "tackle"
    INTERCEPT = "intercept"
    PRESS = "press"
    HOLD = "hold"
    CLEAR = "clear"
    GOALKEEPER = "goalkeeper"


class PassType(str, Enum):
    """Pass execution variants."""

    GROUND = "ground"
    LOFTED = "lofted"
    THROUGH = "through"


class ShotType(str, Enum):
    """Shot execution variants."""

    STANDARD = "standard"
    FINESSE = "finesse"
    VOLLEY = "volley"
    HEADER = "header"


class GoalkeeperActionKind(str, Enum):
    """Specialized goalkeeper action variants."""

    POSITIONING = "positioning"
    CATCH = "catch"
    PARRY = "parry"
    DISTRIBUTION = "distribution"


class ActionPhase(str, Enum):
    """Tick-based action execution lifecycle phase."""

    IDLE = "idle"
    PREPARING = "preparing"
    EXECUTING = "executing"
    RECOVERING = "recovering"


class MoveAction(BaseModel):
    """Off-ball or general locomotion command."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.MOVE] = ActionType.MOVE
    direction: CanonicalAngle
    intensity: FiniteFloat = Field(ge=0.0, le=1.0)


class PassAction(BaseModel):
    """Pass command toward a target coordinate or teammate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.PASS] = ActionType.PASS
    target_position: Position2D
    target_player_id: str | None = Field(default=None, min_length=1)
    pass_type: PassType = PassType.GROUND
    power: FiniteFloat = Field(gt=0.0, le=1.0)


class ShootAction(BaseModel):
    """Shot command along a target direction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.SHOOT] = ActionType.SHOOT
    direction: CanonicalAngle
    power: FiniteFloat = Field(gt=0.0, le=1.0)
    shot_type: ShotType = ShotType.STANDARD


class DribbleAction(BaseModel):
    """Ball-carrying movement command."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.DRIBBLE] = ActionType.DRIBBLE
    direction: CanonicalAngle
    intensity: FiniteFloat = Field(ge=0.0, le=1.0)


class TackleAction(BaseModel):
    """Challenge against a specific opponent player."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.TACKLE] = ActionType.TACKLE
    target_player_id: str = Field(min_length=1)
    timing_tick: int = Field(default=0, ge=0)


class InterceptAction(BaseModel):
    """Move to intercept the ball at a target pitch coordinate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.INTERCEPT] = ActionType.INTERCEPT
    target_position: Position2D


class PressAction(BaseModel):
    """Apply defensive pressure toward an opponent player."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.PRESS] = ActionType.PRESS
    target_player_id: str = Field(min_length=1)


class HoldAction(BaseModel):
    """Shield and retain possession while stationary or shielding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.HOLD] = ActionType.HOLD
    facing_direction: CanonicalAngle | None = None


class ClearAction(BaseModel):
    """Defensive clearance in a chosen direction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.CLEAR] = ActionType.CLEAR
    direction: CanonicalAngle
    power: FiniteFloat = Field(gt=0.0, le=1.0)


class GoalkeeperAction(BaseModel):
    """Role-specific goalkeeper action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: Literal[ActionType.GOALKEEPER] = ActionType.GOALKEEPER
    kind: GoalkeeperActionKind
    target_position: Position2D | None = None
    direction: CanonicalAngle | None = None
    power: FiniteFloat | None = Field(default=None, gt=0.0, le=1.0)


Action = Annotated[
    Union[
        MoveAction,
        PassAction,
        ShootAction,
        DribbleAction,
        TackleAction,
        InterceptAction,
        PressAction,
        HoldAction,
        ClearAction,
        GoalkeeperAction,
    ],
    Field(discriminator="action_type"),
]


class ActionLifecycleState(BaseModel):
    """Tracks preparation, execution, and recovery ticks for one committed action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str | None = Field(default=None, min_length=1)
    phase: ActionPhase = ActionPhase.IDLE
    phase_ticks_remaining: int = Field(default=0, ge=0)
    kick_applied: bool = False
    action: Action | None = None

    @model_validator(mode="after")
    def _validate_lifecycle_consistency(self) -> "ActionLifecycleState":
        if self.phase == ActionPhase.IDLE:
            if (
                self.action_id is not None
                or self.action is not None
                or self.phase_ticks_remaining != 0
                or self.kick_applied
            ):
                raise ValueError("IDLE lifecycle cannot carry an active action or ticks.")
            return self
        if self.action_id is None or self.action is None:
            raise ValueError("Non-IDLE lifecycle requires action_id and action.")
        return self

    @property
    def is_busy(self) -> bool:
        """Return True while the player is executing or recovering from an action."""
        return self.phase != ActionPhase.IDLE

    @property
    def can_voluntarily_cancel(self) -> bool:
        """Allow voluntary cancellation only while idle or in preparation."""
        return self.phase in {ActionPhase.IDLE, ActionPhase.PREPARING}
