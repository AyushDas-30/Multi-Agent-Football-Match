"""Unit tests for PlayerState, BallState, MatchClockState, and WorldState schemas."""

import math

from pydantic import ValidationError
import pytest

from simulation.ball_state import ActionOrigin, BallPossessionState, BallState, Spin3D
from simulation.actions.schemas import ActionType
from simulation.coordinates import Position2D
from simulation.player_state import (
    GoalkeeperState,
    PlayerAvailability,
    PlayerRole,
    PlayerState,
)
from simulation.world_state import (
    MatchClockState,
    MatchPeriod,
    MatchPlayPhase,
    RestartState,
    RestartType,
    WorldState,
)


def _make_squad(team_id: str, start_x: float) -> list[PlayerState]:
    roles = [
        PlayerRole.GK,
        PlayerRole.LB,
        PlayerRole.CB,
        PlayerRole.CB,
        PlayerRole.RB,
        PlayerRole.CDM,
        PlayerRole.CM,
        PlayerRole.CM,
        PlayerRole.LW,
        PlayerRole.ST,
        PlayerRole.RW,
    ]
    return [
        PlayerState(
            player_id=f"{team_id}_{index}",
            team_id=team_id,
            role=role,
            x=start_x + index,
            y=5.0 + index * 5.0,
        )
        for index, role in enumerate(roles)
    ]


def test_player_state_defaults_and_invariants() -> None:
    gk = PlayerState(player_id="gk_1", team_id="home", role=PlayerRole.GK, x=2.0, y=34.0)
    assert gk.is_goalkeeper is True
    assert gk.goalkeeper_state == GoalkeeperState()
    assert not hasattr(gk, "has_ball")

    mid = PlayerState(
        player_id="cm_1",
        team_id="home",
        role=PlayerRole.CM,
        x=52.0,
        y=34.0,
        vx=3.0,
        vy=4.0,
        facing_angle=2.0 * math.pi,
    )
    assert mid.position == Position2D(x=52.0, y=34.0)
    assert mid.speed_mps == pytest.approx(5.0)
    assert mid.facing_angle == pytest.approx(0.0)
    assert mid.goalkeeper_state is None

    with pytest.raises(ValidationError):
        PlayerState(
            player_id="bad_cm",
            team_id="home",
            role=PlayerRole.CM,
            x=52.0,
            y=34.0,
            goalkeeper_state=GoalkeeperState(),
        )
    with pytest.raises(ValidationError):
        PlayerState(player_id="bad_stam", team_id="home", role=PlayerRole.CM, x=1.0, y=1.0, stamina=101.0)
    with pytest.raises(ValidationError):
        mid.x = 60.0  # type: ignore[misc]


def test_ball_state_possession_invariants() -> None:
    free_ball = BallState(possession_state=BallPossessionState.FREE)
    assert free_ball.owner_id is None
    assert free_ball.position == Position2D(x=52.5, y=34.0)

    controlled = BallState(
        x=40.0,
        y=20.0,
        vx=3.0,
        vy=4.0,
        spin=Spin3D(spin_z=1.2),
        possession_state=BallPossessionState.CONTROLLED,
        owner_id="home_9",
        last_touch_player_id="home_9",
        last_touch_team_id="home",
        action_origin=ActionOrigin(
            action_id="act_1",
            action_type=ActionType.DRIBBLE,
            player_id="home_9",
            team_id="home",
            origin_x=39.0,
            origin_y=20.0,
            origin_tick=12,
        ),
    )
    assert controlled.ground_speed_mps == pytest.approx(5.0)

    with pytest.raises(ValidationError):
        BallState(possession_state=BallPossessionState.CONTROLLED, owner_id=None)
    with pytest.raises(ValidationError):
        BallState(possession_state=BallPossessionState.IN_FLIGHT, owner_id="home_9")
    with pytest.raises(ValidationError):
        BallState(last_touch_player_id="home_9", last_touch_team_id=None)


def test_world_state_full_22_players_and_derived_possession() -> None:
    players = tuple(_make_squad("home", 10.0) + _make_squad("away", 70.0))
    world = WorldState(
        match_id="match_001",
        tick=100,
        sequence_number=100,
        simulation_time_seconds=5.0,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=125.0),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        home_attacks_positive_x=True,
        ball=BallState(
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="home_9",
            last_touch_player_id="home_9",
            last_touch_team_id="home",
        ),
        players=players,
    )
    assert len(world.players) == 22
    assert world.ball_owner_id == "home_9"
    assert world.player_has_ball("home_9") is True
    assert world.player_has_ball("away_9") is False
    assert world.clock.display_minute == 2
    assert world.team_attacks_positive_x("home") is True
    assert world.team_attacks_positive_x("away") is False

    round_trip = WorldState.model_validate_json(world.model_dump_json())
    assert round_trip == world


def test_world_state_rejects_invalid_rosters_owners_and_phases() -> None:
    home_players = _make_squad("home", 10.0)
    away_players = _make_squad("away", 70.0)

    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="same",
            away_team_id="same",
            play_phase=MatchPlayPhase.KICK_OFF,
            restart=RestartState(
                restart_type=RestartType.KICK_OFF,
                team_id="same",
                spot=Position2D(x=52.5, y=34.0),
            ),
        )

    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="home",
            away_team_id="away",
            play_phase=MatchPlayPhase.LIVE,
            ball=BallState(possession_state=BallPossessionState.DEAD),
            players=tuple(home_players + away_players),
        )

    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="home",
            away_team_id="away",
            play_phase=MatchPlayPhase.LIVE,
            ball=BallState(
                possession_state=BallPossessionState.CONTROLLED,
                owner_id="missing_player",
            ),
            players=tuple(home_players + away_players),
        )

    injured_home = list(home_players)
    injured_home[0] = injured_home[0].model_copy(
        update={"availability": PlayerAvailability.SENT_OFF}
    )
    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="home",
            away_team_id="away",
            play_phase=MatchPlayPhase.LIVE,
            ball=BallState(
                possession_state=BallPossessionState.CONTROLLED,
                owner_id="home_0",
            ),
            players=tuple(injured_home + away_players),
        )

    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="home",
            away_team_id="away",
            clock=MatchClockState(period=MatchPeriod.SECOND_HALF),
            home_attacks_positive_x=True,
            play_phase=MatchPlayPhase.LIVE,
            ball=BallState(possession_state=BallPossessionState.FREE),
        )

    with pytest.raises(ValidationError):
        WorldState(
            match_id="m",
            home_team_id="home",
            away_team_id="away",
            play_phase=MatchPlayPhase.STOPPAGE,
            restart=RestartState(
                restart_type=RestartType.THROW_IN,
                team_id="home",
                spot=Position2D(x=30.0, y=0.0),
                taker_id="away_1",
            ),
            players=tuple(home_players + away_players),
        )

    full_time = WorldState(
        match_id="m",
        home_team_id="home",
        away_team_id="away",
        clock=MatchClockState(period=MatchPeriod.FULL_TIME),
        play_phase=MatchPlayPhase.FULL_TIME,
        ball=BallState(possession_state=BallPossessionState.DEAD),
    )
    assert full_time.clock.display_minute == 90
