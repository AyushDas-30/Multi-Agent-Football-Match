"""Unit tests for Pitch geometry, markings, goal mouths, and boundary helpers."""

import pytest

from simulation.coordinates import Position2D, TeamSide
from simulation.pitch import Pitch


def test_pitch_markings_and_goal_geometry() -> None:
    pitch = Pitch()
    assert pitch.length_m == 105.0
    assert pitch.width_m == 68.0
    assert pitch.halfway_x == 52.5
    assert pitch.center == Position2D(x=52.5, y=34.0)

    assert pitch.west_goal.goal_line_x == 0.0
    assert pitch.west_goal.y_min == pytest.approx(30.34)
    assert pitch.west_goal.y_max == pytest.approx(37.66)
    assert pitch.west_goal.height_max == pytest.approx(2.44)
    assert pitch.east_goal.center == Position2D(x=105.0, y=34.0)
    assert pitch.west_goal.posts == (
        Position2D(x=0.0, y=30.34),
        Position2D(x=0.0, y=37.66),
    )

    assert pitch.west_goal.is_within_opening(y=34.0, height=1.2, margin_m=0.11) is True
    assert pitch.west_goal.is_within_opening(y=30.35, height=1.2, margin_m=0.11) is False
    assert pitch.west_goal.is_within_opening(y=34.0, height=2.40, margin_m=0.11) is False

    assert pitch.west_penalty_spot == Position2D(x=11.0, y=34.0)
    assert pitch.east_penalty_spot == Position2D(x=94.0, y=34.0)


def test_pitch_boxes_and_team_halves() -> None:
    pitch = Pitch()
    assert pitch.west_penalty_area.contains(Position2D(x=16.5, y=34.0)) is True
    assert pitch.west_penalty_area.contains(Position2D(x=16.6, y=34.0)) is False
    assert pitch.east_goal_area.contains(Position2D(x=100.0, y=34.0)) is True
    assert pitch.east_goal_area.contains(Position2D(x=99.0, y=34.0)) is False

    assert pitch.attacking_goal(TeamSide.HOME, True) == pitch.east_goal
    assert pitch.defending_goal(TeamSide.HOME, True) == pitch.west_goal
    assert pitch.defending_penalty_area(TeamSide.HOME, True) == pitch.west_penalty_area
    assert pitch.defending_goal_area(TeamSide.AWAY, True) == pitch.east_goal_area

    assert pitch.attacking_goal(TeamSide.HOME, False) == pitch.west_goal
    assert pitch.defending_penalty_area(TeamSide.HOME, False) == pitch.east_penalty_area

    assert pitch.is_in_own_half(Position2D(x=25.0, y=34.0), TeamSide.HOME, True) is True
    assert pitch.is_in_own_half(Position2D(x=60.0, y=34.0), TeamSide.HOME, True) is False
    assert pitch.is_in_own_half(Position2D(x=60.0, y=34.0), TeamSide.HOME, False) is True


def test_pitch_containment_clamping_and_center_circle() -> None:
    pitch = Pitch()
    assert pitch.contains(Position2D(x=0.4, y=0.4), margin_m=0.4) is True
    assert pitch.contains(Position2D(x=0.39, y=0.4), margin_m=0.4) is False
    assert pitch.clamp_position(Position2D(x=-5.0, y=70.0), margin_m=0.4) == Position2D(
        x=0.4, y=67.6
    )

    assert pitch.is_in_center_circle(Position2D(x=52.5 + 9.14, y=34.0)) is True
    assert pitch.is_in_center_circle(Position2D(x=52.5 + 9.16, y=34.0)) is False
