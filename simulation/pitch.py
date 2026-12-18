"""Pitch geometry, markings, goal mouths, and spatial containment queries."""

from pydantic import BaseModel, ConfigDict, Field

from simulation.config import PitchConfig
from simulation.coordinates import (
    Position2D,
    TeamSide,
    distance_2d,
    team_attacks_positive_x,
)


class PitchBox(BaseModel):
    """Axis-aligned rectangular region on the 2D pitch plane."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def contains(self, position: Position2D) -> bool:
        """Return True when position lies inside or on the box boundary."""
        return (
            self.x_min <= position.x <= self.x_max
            and self.y_min <= position.y <= self.y_max
        )


class GoalMouth(BaseModel):
    """3D goal opening located on one goal line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    goal_line_x: float
    y_min: float
    y_max: float
    height_max: float

    @property
    def center(self) -> Position2D:
        """Center point on the goal line between the posts."""
        return Position2D(x=self.goal_line_x, y=(self.y_min + self.y_max) / 2.0)

    @property
    def posts(self) -> tuple[Position2D, Position2D]:
        """South (y_min) and North (y_max) goalpost coordinates."""
        return (
            Position2D(x=self.goal_line_x, y=self.y_min),
            Position2D(x=self.goal_line_x, y=self.y_max),
        )

    def is_within_opening(self, y: float, height: float, margin_m: float = 0.0) -> bool:
        """Return True if (y, height) lies inside the posts and below the crossbar."""
        return (
            (self.y_min + margin_m) < y < (self.y_max - margin_m)
            and 0.0 <= height < (self.height_max - margin_m)
        )


class Pitch(BaseModel):
    """Authoritative 105 m x 68 m pitch geometry derived from PitchConfig."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: PitchConfig = Field(default_factory=PitchConfig)

    @property
    def length_m(self) -> float:
        """Pitch length along x in metres."""
        return self.config.length_m

    @property
    def width_m(self) -> float:
        """Pitch width along y in metres."""
        return self.config.width_m

    @property
    def halfway_x(self) -> float:
        """x-coordinate of the halfway line."""
        return self.config.length_m / 2.0

    @property
    def center(self) -> Position2D:
        """Center spot coordinates."""
        return Position2D(x=self.halfway_x, y=self.config.width_m / 2.0)

    @property
    def west_goal(self) -> GoalMouth:
        """Goal mouth on the x = 0.0 goal line."""
        return self._build_goal_mouth(0.0)

    @property
    def east_goal(self) -> GoalMouth:
        """Goal mouth on the x = length_m goal line."""
        return self._build_goal_mouth(self.config.length_m)

    @property
    def west_penalty_area(self) -> PitchBox:
        """Penalty area defending the x = 0.0 goal."""
        return self._centered_end_box(
            self.config.penalty_area_length_m,
            self.config.penalty_area_width_m,
            east_end=False,
        )

    @property
    def east_penalty_area(self) -> PitchBox:
        """Penalty area defending the x = length_m goal."""
        return self._centered_end_box(
            self.config.penalty_area_length_m,
            self.config.penalty_area_width_m,
            east_end=True,
        )

    @property
    def west_goal_area(self) -> PitchBox:
        """Goal area (6-yard box) defending the x = 0.0 goal."""
        return self._centered_end_box(
            self.config.goal_area_length_m,
            self.config.goal_area_width_m,
            east_end=False,
        )

    @property
    def east_goal_area(self) -> PitchBox:
        """Goal area (6-yard box) defending the x = length_m goal."""
        return self._centered_end_box(
            self.config.goal_area_length_m,
            self.config.goal_area_width_m,
            east_end=True,
        )

    @property
    def west_penalty_spot(self) -> Position2D:
        """Penalty spot defending the x = 0.0 goal."""
        return Position2D(
            x=self.config.penalty_spot_distance_m,
            y=self.config.width_m / 2.0,
        )

    @property
    def east_penalty_spot(self) -> Position2D:
        """Penalty spot defending the x = length_m goal."""
        return Position2D(
            x=self.config.length_m - self.config.penalty_spot_distance_m,
            y=self.config.width_m / 2.0,
        )

    def contains(self, position: Position2D, margin_m: float = 0.0) -> bool:
        """Return True when position lies within pitch bounds inset by margin_m."""
        return (
            margin_m <= position.x <= self.config.length_m - margin_m
            and margin_m <= position.y <= self.config.width_m - margin_m
        )

    def clamp_position(self, position: Position2D, margin_m: float = 0.0) -> Position2D:
        """Clamp position into [margin_m, length - margin_m] x [margin_m, width - margin_m]."""
        max_x = max(margin_m, self.config.length_m - margin_m)
        max_y = max(margin_m, self.config.width_m - margin_m)
        return Position2D(
            x=min(max(position.x, margin_m), max_x),
            y=min(max(position.y, margin_m), max_y),
        )

    def is_in_center_circle(self, position: Position2D) -> bool:
        """Return True when position lies inside or on the center circle."""
        return distance_2d(position, self.center) <= self.config.center_circle_radius_m

    def is_in_own_half(
        self, position: Position2D, side: TeamSide, home_attacks_positive_x: bool
    ) -> bool:
        """Return True if position is on the specified team's defending half."""
        attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
        if attacks_pos:
            return position.x <= self.halfway_x
        return position.x >= self.halfway_x

    def attacking_goal(self, side: TeamSide, home_attacks_positive_x: bool) -> GoalMouth:
        """Return the GoalMouth that the specified team is attacking."""
        attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
        return self.east_goal if attacks_pos else self.west_goal

    def defending_goal(self, side: TeamSide, home_attacks_positive_x: bool) -> GoalMouth:
        """Return the GoalMouth that the specified team is defending."""
        attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
        return self.west_goal if attacks_pos else self.east_goal

    def defending_penalty_area(
        self, side: TeamSide, home_attacks_positive_x: bool
    ) -> PitchBox:
        """Return the penalty box that the specified team defends."""
        attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
        return self.west_penalty_area if attacks_pos else self.east_penalty_area

    def defending_goal_area(
        self, side: TeamSide, home_attacks_positive_x: bool
    ) -> PitchBox:
        """Return the goal area that the specified team defends."""
        attacks_pos = team_attacks_positive_x(side, home_attacks_positive_x)
        return self.west_goal_area if attacks_pos else self.east_goal_area

    def _build_goal_mouth(self, goal_line_x: float) -> GoalMouth:
        half_goal = self.config.goal_width_m / 2.0
        center_y = self.config.width_m / 2.0
        return GoalMouth(
            goal_line_x=goal_line_x,
            y_min=center_y - half_goal,
            y_max=center_y + half_goal,
            height_max=self.config.goal_height_m,
        )

    def _centered_end_box(
        self, box_length_m: float, box_width_m: float, east_end: bool
    ) -> PitchBox:
        half_w = box_width_m / 2.0
        center_y = self.config.width_m / 2.0
        x_min = self.config.length_m - box_length_m if east_end else 0.0
        x_max = self.config.length_m if east_end else box_length_m
        return PitchBox(
            x_min=x_min,
            x_max=x_max,
            y_min=center_y - half_w,
            y_max=center_y + half_w,
        )
