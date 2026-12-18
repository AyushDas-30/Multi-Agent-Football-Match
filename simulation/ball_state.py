"""Typed authoritative ball state schema."""

from enum import Enum
import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simulation.actions.schemas import ActionType
from simulation.coordinates import (
    PITCH_CENTER_X,
    PITCH_CENTER_Y,
    FiniteFloat,
    Position2D,
    Position3D,
    Velocity3D,
)


class BallPossessionState(str, Enum):
    """Authoritative ball control status from Section 13.8."""

    CONTROLLED = "controlled"
    IN_FLIGHT = "in_flight"
    FREE = "free"
    CONTESTED = "contested"
    DEAD = "dead"


class Spin3D(BaseModel):
    """Optional 3D angular velocity of the ball in radians per second."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spin_x: FiniteFloat = 0.0
    spin_y: FiniteFloat = 0.0
    spin_z: FiniteFloat = 0.0


class ActionOrigin(BaseModel):
    """Records the kick or touch that initiated the ball's current trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str = Field(min_length=1)
    action_type: ActionType
    player_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    origin_x: FiniteFloat
    origin_y: FiniteFloat
    origin_tick: int = Field(ge=0)


class BallState(BaseModel):
    """Immutable authoritative state for the match ball."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: FiniteFloat = PITCH_CENTER_X
    y: FiniteFloat = PITCH_CENTER_Y
    height: FiniteFloat = Field(default=0.0, ge=0.0)
    vx: FiniteFloat = 0.0
    vy: FiniteFloat = 0.0
    vz: FiniteFloat = 0.0
    spin: Spin3D | None = None
    possession_state: BallPossessionState = BallPossessionState.DEAD
    owner_id: str | None = Field(default=None, min_length=1)
    last_touch_player_id: str | None = Field(default=None, min_length=1)
    last_touch_team_id: str | None = Field(default=None, min_length=1)
    action_origin: ActionOrigin | None = None

    @model_validator(mode="after")
    def _validate_possession_and_last_touch(self) -> "BallState":
        if self.possession_state == BallPossessionState.CONTROLLED:
            if self.owner_id is None:
                raise ValueError("Controlled ball state requires owner_id.")
        elif self.owner_id is not None:
            raise ValueError("Only Controlled ball state may specify owner_id.")
        if (self.last_touch_player_id is None) != (self.last_touch_team_id is None):
            raise ValueError(
                "last_touch_player_id and last_touch_team_id must be set together."
            )
        return self

    @property
    def position(self) -> Position2D:
        """Return 2D ground-plane projection of ball coordinates."""
        return Position2D(x=self.x, y=self.y)

    @property
    def position_3d(self) -> Position3D:
        """Return 3D ball coordinates including height."""
        return Position3D(x=self.x, y=self.y, height=self.height)

    @property
    def velocity(self) -> Velocity3D:
        """Return 3D ball velocity vector."""
        return Velocity3D(vx=self.vx, vy=self.vy, vz=self.vz)

    @property
    def ground_speed_mps(self) -> float:
        """Planar speed in metres per second."""
        return math.hypot(self.vx, self.vy)
