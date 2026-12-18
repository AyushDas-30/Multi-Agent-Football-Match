"""Typed player state schema."""

from enum import Enum
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.actions.schemas import ActionLifecycleState
from simulation.coordinates import CanonicalAngle, FiniteFloat, Position2D, Velocity2D


class PlayerRole(str, Enum):
    """Tactical player role identifiers."""

    GK = "gk"
    CB = "cb"
    LB = "lb"
    RB = "rb"
    LWB = "lwb"
    RWB = "rwb"
    CDM = "cdm"
    CM = "cm"
    CAM = "cam"
    LM = "lm"
    RM = "rm"
    LW = "lw"
    RW = "rw"
    CF = "cf"
    ST = "st"


class PlayerAvailability(str, Enum):
    """Match participation status for a player."""

    AVAILABLE = "available"
    INJURED = "injured"
    SENT_OFF = "sent_off"
    SUBSTITUTED = "substituted"


class MovementConstraints(BaseModel):
    """Per-player physical movement limits in SI units."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_speed_mps: FiniteFloat = Field(default=8.5, gt=0.0)
    max_acceleration_mps2: FiniteFloat = Field(default=5.0, gt=0.0)
    max_deceleration_mps2: FiniteFloat = Field(default=7.0, gt=0.0)
    max_turn_rate_radps: FiniteFloat = Field(default=4.0, gt=0.0)


class GoalkeeperState(BaseModel):
    """Goalkeeper-specific state when a player holds the GK role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_diving: bool = False
    dive_direction: CanonicalAngle | None = None
    dive_ticks_remaining: int = Field(default=0, ge=0)
    can_handle_ball: bool = True


class PlayerState(BaseModel):
    """Immutable state snapshot for a single player.

    Possession ownership is derived from WorldState / BallState rather than
    stored here so that only one authoritative ball owner exists.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    role: PlayerRole
    x: FiniteFloat
    y: FiniteFloat
    vx: FiniteFloat = 0.0
    vy: FiniteFloat = 0.0
    facing_angle: CanonicalAngle = 0.0
    stamina: FiniteFloat = Field(default=100.0, ge=0.0, le=100.0)
    movement_constraints: MovementConstraints = Field(default_factory=MovementConstraints)
    action_state: ActionLifecycleState = Field(default_factory=ActionLifecycleState)
    availability: PlayerAvailability = PlayerAvailability.AVAILABLE
    yellow_cards: int = Field(default=0, ge=0, le=2)
    red_card: bool = False
    goalkeeper_state: GoalkeeperState | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_goalkeeper_state(cls, data: Any) -> Any:
        if isinstance(data, dict):
            role = data.get("role")
            is_gk = role in (PlayerRole.GK, PlayerRole.GK.value)
            if is_gk and data.get("goalkeeper_state") is None:
                return {**data, "goalkeeper_state": {}}
        return data

    @model_validator(mode="after")
    def _validate_goalkeeper_state(self) -> "PlayerState":
        if self.role != PlayerRole.GK and self.goalkeeper_state is not None:
            raise ValueError("Non-goalkeeper players cannot carry goalkeeper_state.")
        return self

    @property
    def position(self) -> Position2D:
        """Return 2D pitch coordinates."""
        return Position2D(x=self.x, y=self.y)

    @property
    def velocity(self) -> Velocity2D:
        """Return 2D velocity vector."""
        return Velocity2D(vx=self.vx, vy=self.vy)

    @property
    def speed_mps(self) -> float:
        """Current planar speed in metres per second."""
        return math.hypot(self.vx, self.vy)

    @property
    def is_goalkeeper(self) -> bool:
        """Return True if this player occupies the goalkeeper role."""
        return self.role == PlayerRole.GK
