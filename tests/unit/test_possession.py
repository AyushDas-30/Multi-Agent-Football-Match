"""Unit tests for authoritative ball possession, tie-breaks, contests, and deflections."""

import pytest

from simulation.actions.schemas import ActionType
from simulation.ball_state import ActionOrigin, BallPossessionState, BallState
from simulation.config import PhysicsConfig
from simulation.physics.possession import ContactOutcome, resolve_possession
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import MatchPlayPhase, WorldState


def _player(
    player_id: str,
    team_id: str,
    x: float,
    y: float = 34.0,
    vx: float = 0.0,
    vy: float = 0.0,
) -> PlayerState:
    return PlayerState(
        player_id=player_id,
        team_id=team_id,
        role=PlayerRole.CM,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
    )


def test_dead_ball_stays_dead_and_slow_free_ball_grants_control() -> None:
    physics = PhysicsConfig()
    p1 = _player("home_1", "home", 52.5)
    p2 = _player("away_1", "away", 60.0)

    dead = BallState(possession_state=BallPossessionState.DEAD)
    res_dead = resolve_possession(dead, (p1, p2), physics, dt=0.05, seed=1, tick=1)
    assert res_dead.ball.possession_state == BallPossessionState.DEAD
    assert res_dead.ball.owner_id is None
    assert res_dead.contacts == ()

    free = BallState(x=52.7, y=34.0, vx=4.0, possession_state=BallPossessionState.FREE)
    res_ctrl = resolve_possession(free, (p1, p2), physics, dt=0.05, seed=1, tick=1)
    assert res_ctrl.ball.possession_state == BallPossessionState.CONTROLLED
    assert res_ctrl.ball.owner_id == "home_1"
    assert res_ctrl.ball.last_touch_player_id == "home_1"
    assert res_ctrl.ball.last_touch_team_id == "home"
    assert res_ctrl.contacts[0].outcome == ContactOutcome.CONTROLLED

    world = WorldState(
        match_id="m",
        home_team_id="home",
        away_team_id="away",
        play_phase=MatchPlayPhase.LIVE,
        ball=res_ctrl.ball,
        players=(p1, p2),
    )
    assert world.player_has_ball("home_1") is True
    assert world.player_has_ball("away_1") is False


def test_fast_ball_deflects_and_recomputes_trajectory_for_second_player() -> None:
    physics = PhysicsConfig(
        first_touch_speed_limit_mps=18.0,
        deflection_restitution=0.5,
        ball_reach_radius_m=1.0,
    )
    blocker = _player("away_1", "away", 52.0)
    rebound_taker = _player("home_2", "home", 49.4)
    shot = BallState(
        x=50.9,
        y=34.0,
        vx=30.0,
        vy=0.0,
        possession_state=BallPossessionState.IN_FLIGHT,
    )
    result = resolve_possession(
        shot, (blocker, rebound_taker), physics, dt=0.05, seed=7, tick=5
    )
    assert len(result.contacts) == 2
    assert result.contacts[0].player_id == "away_1"
    assert result.contacts[0].outcome == ContactOutcome.DEFLECTED
    assert result.contacts[1].player_id == "home_2"
    assert result.contacts[1].outcome == ContactOutcome.CONTROLLED
    assert result.contacts[0].time_of_impact_s < result.contacts[1].time_of_impact_s
    assert result.ball.possession_state == BallPossessionState.CONTROLLED
    assert result.ball.owner_id == "home_2"


def test_ascending_time_tie_breaks_and_order_independence() -> None:
    physics = PhysicsConfig(ball_reach_radius_m=1.0)
    early_player = _player("p_early", "home", 51.4)
    late_player = _player("p_late", "away", 52.0)
    ball = BallState(x=50.0, y=34.0, vx=10.0, possession_state=BallPossessionState.FREE)
    r_fwd = resolve_possession(ball, (early_player, late_player), physics, dt=0.05, seed=1, tick=1)
    r_rev = resolve_possession(ball, (late_player, early_player), physics, dt=0.05, seed=1, tick=1)
    assert r_fwd.ball.owner_id == "p_early"
    assert r_rev == r_fwd

    # Exact t=0 tie broken by shortest reach distance
    closer = _player("p_closer", "away", 50.3)
    farther = _player("p_farther", "home", 50.8)
    stationary = BallState(x=50.0, y=34.0, possession_state=BallPossessionState.CONTESTED)
    dist_fwd = resolve_possession(stationary, (farther, closer), physics, dt=0.05, seed=1, tick=1)
    dist_rev = resolve_possession(stationary, (closer, farther), physics, dt=0.05, seed=1, tick=1)
    assert dist_fwd.ball.owner_id == "p_closer"
    assert dist_rev == dist_fwd

    # Exact t=0 and distance tie broken deterministically by seeded draw over sorted IDs
    tied_a = _player("alpha", "home", 49.5)
    tied_b = _player("beta", "away", 50.5)
    winners = {
        resolve_possession(stationary, (tied_a, tied_b), physics, dt=0.05, seed=s, tick=1).ball.owner_id
        for s in range(25)
    }
    assert winners == {"alpha", "beta"}
    assert resolve_possession(stationary, (tied_a, tied_b), physics, dt=0.05, seed=42, tick=3) == (
        resolve_possession(stationary, (tied_b, tied_a), physics, dt=0.05, seed=42, tick=3)
    )


def test_controlled_ball_contests_and_loss_of_control() -> None:
    physics = PhysicsConfig(ball_reach_radius_m=1.0)
    owner = _player("home_1", "home", 50.0)
    opponent = _player("away_1", "away", 50.9)
    controlled = BallState(
        x=50.4,
        y=34.0,
        possession_state=BallPossessionState.CONTROLLED,
        owner_id="home_1",
        last_touch_player_id="home_1",
        last_touch_team_id="home",
    )
    contested = resolve_possession(controlled, (owner, opponent), physics, dt=0.05, tick=4)
    assert contested.ball.possession_state == BallPossessionState.CONTESTED
    assert contested.ball.owner_id is None
    assert contested.ball.last_touch_player_id == "home_1"
    assert contested.contacts[0].outcome == ContactOutcome.CONTESTED

    far_owner = _player("home_1", "home", 45.0)
    lost = resolve_possession(controlled, (far_owner,), physics, dt=0.05, tick=4)
    assert lost.ball.possession_state == BallPossessionState.FREE
    assert lost.ball.owner_id is None
    assert lost.contacts[0].outcome == ContactOutcome.LOST_CONTROL

    sent_off_owner = owner.model_copy(update={"availability": PlayerAvailability.SENT_OFF})
    lost_unavailable = resolve_possession(controlled, (sent_off_owner,), physics, dt=0.05, tick=4)
    assert lost_unavailable.ball.possession_state == BallPossessionState.FREE
    assert lost_unavailable.ball.owner_id is None


def test_kick_origin_cooldown_prevents_instant_self_reclaim() -> None:
    physics = PhysicsConfig(self_reclaim_cooldown_ticks=2)
    kicker = _player("home_1", "home", 50.0)
    ball = BallState(
        x=50.4,
        y=34.0,
        vx=5.0,
        possession_state=BallPossessionState.IN_FLIGHT,
        last_touch_player_id="home_1",
        last_touch_team_id="home",
        action_origin=ActionOrigin(
            action_id="pass_1",
            action_type=ActionType.PASS,
            player_id="home_1",
            team_id="home",
            origin_x=50.0,
            origin_y=34.0,
            origin_tick=10,
        ),
    )
    same_tick = resolve_possession(ball, (kicker,), physics, dt=0.05, tick=10)
    assert same_tick.ball.owner_id is None

    after_cooldown = resolve_possession(ball, (kicker,), physics, dt=0.05, tick=13)
    assert after_cooldown.ball.owner_id == "home_1"
