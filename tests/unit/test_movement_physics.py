"""Unit tests for player movement, turn rate, braking, boundaries, and fatigue."""

import math

import pytest

from simulation.config import PhysicsConfig
from simulation.pitch import Pitch
from simulation.physics.movement import (
    MovementCommand,
    effective_max_speed,
    step_player_movement,
    step_player_stamina,
)
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState


def test_turn_rate_acceleration_and_speed_cap() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    dt = 0.05
    player = PlayerState(
        player_id="p1",
        team_id="home",
        role=PlayerRole.CM,
        x=50.0,
        y=34.0,
        facing_angle=0.0,
    )
    cmd = MovementCommand(direction=math.pi / 2.0, intensity=1.0)
    stepped = step_player_movement(player, cmd, pitch, physics, dt)

    # Turn rate 4.0 rad/s * 0.05s = 0.2 rad max
    assert stepped.facing_angle == pytest.approx(0.2)
    # Acceleration 5.0 m/s^2 * 0.05s = 0.25 m/s
    assert stepped.vx == pytest.approx(0.0, abs=1e-12)
    assert stepped.vy == pytest.approx(0.25)
    assert stepped.y == pytest.approx(34.0 + 0.25 * dt)

    # Speed cannot exceed max_speed_mps even if starting above it
    fast_player = player.model_copy(update={"vx": 8.4, "vy": 0.0})
    east_cmd = MovementCommand(direction=0.0, intensity=1.0)
    capped = step_player_movement(fast_player, east_cmd, pitch, physics, dt)
    assert capped.vx == pytest.approx(8.5)
    assert capped.x == pytest.approx(50.0 + 8.5 * dt)


def test_coasting_brakes_to_zero_without_reversing() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    dt = 0.05
    player = PlayerState(
        player_id="p1",
        team_id="home",
        role=PlayerRole.CM,
        x=50.0,
        y=34.0,
        vx=0.5,
        vy=0.0,
        facing_angle=0.25,
    )
    step1 = step_player_movement(player, None, pitch, physics, dt)
    # Deceleration 7.0 * 0.05 = 0.35 -> vx drops to 0.15
    assert step1.vx == pytest.approx(0.15)
    assert step1.facing_angle == pytest.approx(0.25)

    step2 = step_player_movement(step1, None, pitch, physics, dt)
    assert step2.vx == pytest.approx(0.0)
    assert step2.vy == pytest.approx(0.0)


def test_boundary_clamp_and_fatigue_speed_reduction() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    dt = 0.05
    edge_player = PlayerState(
        player_id="p_edge",
        team_id="home",
        role=PlayerRole.RW,
        x=104.5,
        y=67.5,
        vx=8.0,
        vy=8.0,
    )
    cmd = MovementCommand(direction=math.pi / 4.0, intensity=1.0)
    clamped = step_player_movement(edge_player, cmd, pitch, physics, dt)
    assert clamped.x == pytest.approx(105.0 - physics.player_radius_m)
    assert clamped.y == pytest.approx(68.0 - physics.player_radius_m)
    assert clamped.vx == pytest.approx(0.0)
    assert clamped.vy == pytest.approx(0.0)

    # Fatigue lowers effective max speed
    tired = edge_player.model_copy(update={"stamina": 0.0})
    assert effective_max_speed(tired, physics) == pytest.approx(
        8.5 * physics.min_stamina_speed_factor
    )
    # High speed drains stamina; stationary recovers stamina
    sprinting = edge_player.model_copy(update={"vx": 8.5, "vy": 0.0, "stamina": 50.0})
    drained = step_player_stamina(sprinting, physics, dt=1.0)
    assert drained.stamina < 50.0
    resting = edge_player.model_copy(update={"vx": 0.0, "vy": 0.0, "stamina": 50.0})
    recovered = step_player_stamina(resting, physics, dt=1.0)
    assert recovered.stamina > 50.0

    sent_off = edge_player.model_copy(update={"availability": PlayerAvailability.SENT_OFF})
    frozen = step_player_movement(sent_off, cmd, pitch, physics, dt)
    assert frozen.vx == 0.0
    assert frozen.x == edge_player.x
