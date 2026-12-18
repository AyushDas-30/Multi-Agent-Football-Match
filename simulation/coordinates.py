"""Canonical 2D/3D pitch coordinate conventions and geometric transformations.

Coordinate system conventions:
- Pitch dimensions: nominal 105.0 m (x) by 68.0 m (y).
- Origin (0.0, 0.0): bottom-left corner of the pitch.
- +x axis (East): length of the pitch from x=0.0 to x=105.0.
- +y axis (North): width of the pitch from y=0.0 to y=68.0.
- height (z): vertical height above ground in metres (height >= 0.0).
- Angles: radians in [-pi, pi], measured counter-clockwise from +x (East).
- Half-time end swap: in the first half Home defends x=0.0 and attacks x=105.0;
  in the second half teams swap ends so Home defends x=105.0 and attacks x=0.0.
"""

from enum import Enum
import math
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

PITCH_LENGTH_METERS: float = 105.0
PITCH_WIDTH_METERS: float = 68.0
PITCH_CENTER_X: float = PITCH_LENGTH_METERS / 2.0
PITCH_CENTER_Y: float = PITCH_WIDTH_METERS / 2.0


def require_finite(value: float) -> float:
    """Ensure a numeric coordinate or angle is finite (not NaN or infinity)."""
    if not math.isfinite(value):
        raise ValueError(f"Value must be finite, got {value!r}")
    return float(value)


def normalize_angle(angle_rad: float) -> float:
    """Wrap any finite angle in radians into the canonical interval [-pi, pi]."""
    angle = require_finite(angle_rad)
    if -math.pi <= angle <= math.pi:
        return angle
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped == -math.pi and angle > 0.0:
        return math.pi
    return wrapped


FiniteFloat = Annotated[float, AfterValidator(require_finite)]
CanonicalAngle = Annotated[float, AfterValidator(normalize_angle)]


class TeamSide(str, Enum):
    """Canonical side designation for the two competing teams."""

    HOME = "home"
    AWAY = "away"


class Position2D(BaseModel):
    """Immutable 2D pitch coordinates in metres."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: FiniteFloat
    y: FiniteFloat


class Position3D(BaseModel):
    """Immutable 3D coordinates in metres, with height >= 0 above ground."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: FiniteFloat
    y: FiniteFloat
    height: FiniteFloat = Field(default=0.0, ge=0.0)


class Velocity2D(BaseModel):
    """Immutable 2D velocity vector in metres per second."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vx: FiniteFloat = 0.0
    vy: FiniteFloat = 0.0


class Velocity3D(BaseModel):
    """Immutable 3D velocity vector in metres per second."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vx: FiniteFloat = 0.0
    vy: FiniteFloat = 0.0
    vz: FiniteFloat = 0.0


def angle_difference(source_rad: float, target_rad: float) -> float:
    """Compute shortest signed angular delta (target - source) in [-pi, pi]."""
    return normalize_angle(require_finite(target_rad) - require_finite(source_rad))


def heading_to_unit_vector(angle_rad: float) -> tuple[float, float]:
    """Convert an angle in radians (CCW from +x) to a unit vector (dx, dy)."""
    angle = require_finite(angle_rad)
    return (math.cos(angle), math.sin(angle))


def unit_vector_to_angle(dx: float, dy: float) -> float:
    """Convert a non-zero 2D vector into an angle in [-pi, pi]."""
    vx = require_finite(dx)
    vy = require_finite(dy)
    if vx == 0.0 and vy == 0.0:
        raise ValueError("Zero vector has no defined direction angle.")
    return math.atan2(vy, vx)


def distance_2d(origin: Position2D, target: Position2D) -> float:
    """Euclidean distance in metres between two 2D positions."""
    return math.hypot(target.x - origin.x, target.y - origin.y)


def angle_to_target(origin: Position2D, target: Position2D) -> float:
    """Angle in [-pi, pi] pointing from origin toward target."""
    return unit_vector_to_angle(target.x - origin.x, target.y - origin.y)


def is_within_pitch(
    position: Position2D,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> bool:
    """Return True when position lies inside [0, length_m] x [0, width_m]."""
    return 0.0 <= position.x <= length_m and 0.0 <= position.y <= width_m


def clamp_to_pitch(
    position: Position2D,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> Position2D:
    """Clamp a 2D position onto the pitch boundary rectangle."""
    clamped_x = min(max(position.x, 0.0), length_m)
    clamped_y = min(max(position.y, 0.0), width_m)
    return Position2D(x=clamped_x, y=clamped_y)


def team_attacks_positive_x(side: TeamSide, home_attacks_positive_x: bool) -> bool:
    """Return True if the specified team attacks toward x = pitch length."""
    if side == TeamSide.HOME:
        return home_attacks_positive_x
    return not home_attacks_positive_x


def attacking_goal_center(
    side: TeamSide,
    home_attacks_positive_x: bool,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> Position2D:
    """Return world coordinates of the goal center the given team attacks."""
    attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
    goal_x = length_m if attacks_pos else 0.0
    return Position2D(x=goal_x, y=width_m / 2.0)


def defending_goal_center(
    side: TeamSide,
    home_attacks_positive_x: bool,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> Position2D:
    """Return world coordinates of the goal center the given team defends."""
    attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
    goal_x = 0.0 if attacks_pos else length_m
    return Position2D(x=goal_x, y=width_m / 2.0)


def world_to_attacking_frame(
    position: Position2D,
    attacks_positive_x: bool,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> Position2D:
    """Transform world coordinates to an attacking-right (+x) frame.

    Rotates 180 degrees around the pitch center when attacking -x so that
    left/right wing orientation is preserved relative to the attacking team.
    """
    if attacks_positive_x:
        return position
    return Position2D(x=length_m - position.x, y=width_m - position.y)


def attacking_frame_to_world(
    position: Position2D,
    attacks_positive_x: bool,
    length_m: float = PITCH_LENGTH_METERS,
    width_m: float = PITCH_WIDTH_METERS,
) -> Position2D:
    """Transform attacking-right (+x) coordinates back to world coordinates."""
    return world_to_attacking_frame(position, attacks_positive_x, length_m, width_m)


def angle_to_attacking_frame(angle_rad: float, attacks_positive_x: bool) -> float:
    """Transform a world heading angle to an attacking-right (+x) frame."""
    angle = normalize_angle(angle_rad)
    if attacks_positive_x:
        return angle
    return normalize_angle(angle + math.pi)
