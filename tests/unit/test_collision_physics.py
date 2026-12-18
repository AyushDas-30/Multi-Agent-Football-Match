"""Unit tests for player collisions and swept contact geometry."""

import pytest

from simulation.coordinates import Position2D, Position3D, Velocity2D, Velocity3D
from simulation.pitch import Pitch
from simulation.physics.collisions import (
    resolve_player_collisions,
    swept_ball_player_contact_time,
    swept_circle_contact_time,
)
from simulation.player_state import PlayerRole, PlayerState


def test_player_collision_separation_and_order_independence() -> None:
    pitch = Pitch()
    p1 = PlayerState(
        player_id="a_p1",
        team_id="home",
        role=PlayerRole.CM,
        x=50.0,
        y=34.0,
        vx=3.0,
        vy=1.0,
    )
    p2 = PlayerState(
        player_id="b_p2",
        team_id="away",
        role=PlayerRole.CB,
        x=50.4,
        y=34.0,
        vx=-1.0,
        vy=1.0,
    )
    resolved = resolve_player_collisions((p1, p2), pitch, player_radius_m=0.4)
    r1, r2 = resolved
    assert r2.x - r1.x == pytest.approx(0.8)
    assert r1.vx == pytest.approx(1.0)
    assert r2.vx == pytest.approx(1.0)
    assert r1.vy == pytest.approx(1.0)
    assert r2.vy == pytest.approx(1.0)

    # Reversing input order produces identical per-player states
    resolved_rev = resolve_player_collisions((p2, p1), pitch, player_radius_m=0.4)
    assert resolved_rev[0] == r2
    assert resolved_rev[1] == r1


def test_swept_circle_fast_shot_and_graze() -> None:
    dt = 0.05
    # Fast shot at 40 m/s moves 2.0 m in 0.05 s straight across 1.0 m reach circle
    t_hit = swept_circle_contact_time(
        pos_a=Position2D(x=10.0, y=34.0),
        vel_a=Velocity2D(vx=40.0, vy=0.0),
        pos_b=Position2D(x=11.5, y=34.0),
        vel_b=Velocity2D(vx=0.0, vy=0.0),
        combined_radius_m=1.0,
        dt=dt,
    )
    # Distance to edge is 1.5 - 1.0 = 0.5 m -> 0.5 / 40.0 = 0.0125 s
    assert t_hit == pytest.approx(0.0125)

    # Tangential graze passes at distance 1.0 (touch) vs 1.01 (miss)
    t_graze = swept_circle_contact_time(
        pos_a=Position2D(x=10.0, y=35.0),
        vel_a=Velocity2D(vx=40.0, vy=0.0),
        pos_b=Position2D(x=11.0, y=34.0),
        vel_b=Velocity2D(vx=0.0, vy=0.0),
        combined_radius_m=1.0,
        dt=dt,
    )
    assert t_graze == pytest.approx(0.025)

    t_miss = swept_circle_contact_time(
        pos_a=Position2D(x=10.0, y=35.01),
        vel_a=Velocity2D(vx=40.0, vy=0.0),
        pos_b=Position2D(x=11.0, y=34.0),
        vel_b=Velocity2D(vx=0.0, vy=0.0),
        combined_radius_m=1.0,
        dt=dt,
    )
    assert t_miss is None


def test_swept_ball_player_contact_respects_reach_height() -> None:
    dt = 0.05
    # Ball overhead above reach height 2.2 m
    overhead = swept_ball_player_contact_time(
        ball_pos=Position3D(x=10.0, y=34.0, height=3.0),
        ball_vel=Velocity3D(vx=20.0, vy=0.0, vz=0.0),
        player_pos=Position2D(x=10.5, y=34.0),
        player_vel=Velocity2D(),
        reach_radius_m=1.0,
        reach_height_m=2.2,
        gravity_mps2=9.81,
        dt=dt,
    )
    assert overhead is None

    # Ball enters planar reach while high, then descends below 2.2 m mid-step
    descending = swept_ball_player_contact_time(
        ball_pos=Position3D(x=10.5, y=34.0, height=2.3),
        ball_vel=Velocity3D(vx=0.0, vy=0.0, vz=-4.0),
        player_pos=Position2D(x=10.5, y=34.0),
        player_vel=Velocity2D(),
        reach_radius_m=1.0,
        reach_height_m=2.2,
        gravity_mps2=9.81,
        dt=dt,
    )
    assert descending is not None
    assert 0.0 < descending < dt
