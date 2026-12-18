"""Unit tests for canonical pitch coordinate conventions and transformations."""

import math

from pydantic import ValidationError
import pytest

from simulation.coordinates import (
    PITCH_CENTER_X,
    PITCH_CENTER_Y,
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    Position2D,
    Position3D,
    TeamSide,
    Velocity2D,
    Velocity3D,
    angle_difference,
    angle_to_attacking_frame,
    angle_to_target,
    attacking_frame_to_world,
    attacking_goal_center,
    clamp_to_pitch,
    defending_goal_center,
    distance_2d,
    heading_to_unit_vector,
    is_within_pitch,
    normalize_angle,
    team_attacks_positive_x,
    unit_vector_to_angle,
    world_to_attacking_frame,
)


def test_pitch_constants_match_specification() -> None:
    assert PITCH_LENGTH_METERS == 105.0
    assert PITCH_WIDTH_METERS == 68.0
    assert PITCH_CENTER_X == 52.5
    assert PITCH_CENTER_Y == 34.0


def test_position_and_velocity_validation() -> None:
    pos = Position2D(x=10.0, y=20.0)
    assert pos.x == 10.0
    assert pos.y == 20.0
    with pytest.raises(ValidationError):
        Position2D(x=float("nan"), y=0.0)
    with pytest.raises(ValidationError):
        Position2D(x=float("inf"), y=0.0)
    with pytest.raises(ValidationError):
        Position3D(x=0.0, y=0.0, height=-0.1)
    assert Velocity2D().vx == 0.0
    assert Velocity3D(vz=1.5).vz == 1.5


def test_angle_normalization_and_shortest_difference() -> None:
    assert normalize_angle(0.0) == pytest.approx(0.0)
    assert normalize_angle(math.pi) == pytest.approx(math.pi)
    assert normalize_angle(-math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(2.0 * math.pi) == pytest.approx(0.0)
    assert normalize_angle(1.5 * math.pi) == pytest.approx(-0.5 * math.pi)
    assert normalize_angle(-1.5 * math.pi) == pytest.approx(0.5 * math.pi)
    assert angle_difference(3.0, -3.0) == pytest.approx((2.0 * math.pi) - 6.0)
    assert angle_difference(-3.0, 3.0) == pytest.approx(-((2.0 * math.pi) - 6.0))


def test_unit_vector_and_target_geometry() -> None:
    dx, dy = heading_to_unit_vector(math.pi / 2.0)
    assert dx == pytest.approx(0.0, abs=1e-12)
    assert dy == pytest.approx(1.0)
    assert unit_vector_to_angle(0.0, -1.0) == pytest.approx(-math.pi / 2.0)
    with pytest.raises(ValueError):
        unit_vector_to_angle(0.0, 0.0)
    origin = Position2D(x=10.0, y=10.0)
    target = Position2D(x=13.0, y=14.0)
    assert distance_2d(origin, target) == pytest.approx(5.0)
    assert angle_to_target(origin, target) == pytest.approx(math.atan2(4.0, 3.0))


def test_pitch_boundary_checks_and_clamping() -> None:
    assert is_within_pitch(Position2D(x=0.0, y=0.0))
    assert is_within_pitch(Position2D(x=105.0, y=68.0))
    assert not is_within_pitch(Position2D(x=-0.01, y=34.0))
    assert not is_within_pitch(Position2D(x=105.01, y=34.0))
    clamped = clamp_to_pitch(Position2D(x=-2.0, y=75.0))
    assert clamped == Position2D(x=0.0, y=68.0)


def test_half_time_end_swap_and_attacking_frame_transforms() -> None:
    assert team_attacks_positive_x(TeamSide.HOME, True) is True
    assert team_attacks_positive_x(TeamSide.AWAY, True) is False
    assert team_attacks_positive_x(TeamSide.HOME, False) is False
    assert team_attacks_positive_x(TeamSide.AWAY, False) is True

    assert attacking_goal_center(TeamSide.HOME, True) == Position2D(x=105.0, y=34.0)
    assert defending_goal_center(TeamSide.HOME, True) == Position2D(x=0.0, y=34.0)
    assert attacking_goal_center(TeamSide.HOME, False) == Position2D(x=0.0, y=34.0)
    assert defending_goal_center(TeamSide.AWAY, False) == Position2D(x=0.0, y=34.0)

    world_pos = Position2D(x=20.0, y=10.0)
    assert world_to_attacking_frame(world_pos, True) == world_pos
    flipped = world_to_attacking_frame(world_pos, False)
    assert flipped == Position2D(x=85.0, y=58.0)
    assert attacking_frame_to_world(flipped, False) == world_pos
    assert angle_to_attacking_frame(0.0, False) == pytest.approx(math.pi)
    assert angle_to_attacking_frame(math.pi / 4.0, False) == pytest.approx(-3.0 * math.pi / 4.0)
