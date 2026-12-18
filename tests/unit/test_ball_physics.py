"""Unit tests for ball rolling friction, air drag, gravity, and ground bounce."""

import pytest

from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.physics.ball import step_ball_physics, sync_controlled_ball
from simulation.player_state import PlayerRole, PlayerState


def test_dead_and_controlled_ball_physics() -> None:
    physics = PhysicsConfig()
    dead_ball = BallState(possession_state=BallPossessionState.DEAD, vx=2.0)
    stopped = step_ball_physics(dead_ball, physics, dt=0.05)
    assert stopped.vx == 0.0
    assert stopped.x == dead_ball.x

    owner = PlayerState(
        player_id="home_9",
        team_id="home",
        role=PlayerRole.ST,
        x=50.0,
        y=34.0,
        vx=4.0,
        vy=0.0,
        facing_angle=0.0,
    )
    controlled = BallState(
        possession_state=BallPossessionState.CONTROLLED,
        owner_id="home_9",
        last_touch_player_id="home_9",
        last_touch_team_id="home",
    )
    synced = sync_controlled_ball(controlled, owner, carry_offset_m=0.5)
    assert synced.x == pytest.approx(50.5)
    assert synced.y == pytest.approx(34.0)
    assert synced.vx == pytest.approx(4.0)
    assert synced.height == 0.0


def test_ground_rolling_friction_stops_at_zero() -> None:
    physics = PhysicsConfig(ball_ground_friction_mps2=2.5)
    dt = 0.05
    ball = BallState(
        x=20.0,
        y=34.0,
        vx=0.2,
        vy=0.0,
        possession_state=BallPossessionState.FREE,
    )
    step1 = step_ball_physics(ball, physics, dt)
    # 0.2 - 2.5 * 0.05 = 0.075 m/s
    assert step1.vx == pytest.approx(0.075)
    assert step1.x == pytest.approx(20.0 + 0.075 * dt)

    step2 = step_ball_physics(step1, physics, dt)
    assert step2.vx == pytest.approx(0.0)
    assert step2.vy == pytest.approx(0.0)
    assert step2.x == pytest.approx(step1.x)


def test_airborne_gravity_drag_and_bounce_settle() -> None:
    physics = PhysicsConfig(
        gravity_mps2=9.81,
        bounce_coefficient=0.6,
        min_bounce_speed_mps=0.25,
        ball_air_drag_per_s=0.0,
    )
    dt = 0.05
    ball = BallState(
        x=30.0,
        y=34.0,
        height=2.0,
        vx=10.0,
        vy=0.0,
        vz=5.0,
        possession_state=BallPossessionState.IN_FLIGHT,
    )
    step1 = step_ball_physics(ball, physics, dt)
    expected_h = 2.0 + 5.0 * dt - 0.5 * 9.81 * dt * dt
    assert step1.height == pytest.approx(expected_h)
    assert step1.vz == pytest.approx(5.0 - 9.81 * dt)
    assert step1.x == pytest.approx(30.0 + 10.0 * dt)

    # Impact and rebound inside a single step
    falling = BallState(
        x=30.0,
        y=34.0,
        height=0.05,
        vx=10.0,
        vy=0.0,
        vz=-5.0,
        possession_state=BallPossessionState.IN_FLIGHT,
    )
    bounced = step_ball_physics(falling, physics, dt)
    assert bounced.height > 0.0
    assert bounced.vz > 0.0

    # Small rebound speed settles onto the ground
    low_drop = BallState(
        x=30.0,
        y=34.0,
        height=0.005,
        vx=4.0,
        vy=0.0,
        vz=-0.1,
        possession_state=BallPossessionState.FREE,
    )
    settled = step_ball_physics(low_drop, physics, dt)
    assert settled.height == 0.0
    assert settled.vz == 0.0

    # Air drag slows horizontal velocity during flight
    drag_physics = PhysicsConfig(ball_air_drag_per_s=0.2)
    dragged = step_ball_physics(ball, drag_physics, dt=0.1)
    assert dragged.vx == pytest.approx(10.0 * (1.0 - 0.2 * 0.1))
