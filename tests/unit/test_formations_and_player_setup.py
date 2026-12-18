"""Unit tests for formations, 22-player initialization, and kick-off WorldState."""

import math

from pydantic import ValidationError
import pytest

from simulation.ball_state import BallPossessionState
from simulation.coordinates import Position2D, TeamSide
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    clamp_player_to_pitch,
    create_kickoff_world_state,
)
from tactics.formations import (
    FormationName,
    FormationSlot,
    FormationTemplate,
    create_twenty_two_players,
)


def test_formation_template_validation() -> None:
    with pytest.raises(ValidationError):
        FormationTemplate(
            name=FormationName.FOUR_THREE_THREE,
            slots=(
                FormationSlot(slot_index=0, role=PlayerRole.GK, x_ratio=0.05, y_ratio=0.5),
            ),
        )
    bad_slots = tuple(
        FormationSlot(
            slot_index=i,
            role=PlayerRole.CM if i == 0 else (PlayerRole.GK if i == 1 else PlayerRole.CM),
            x_ratio=0.2,
            y_ratio=0.1 + i * 0.08,
        )
        for i in range(11)
    )
    with pytest.raises(ValidationError):
        FormationTemplate(name=FormationName.FOUR_FOUR_TWO, slots=bad_slots)


def test_twenty_two_players_formation_placement_and_halves() -> None:
    pitch = Pitch()
    players = create_twenty_two_players(
        home_team_id="liverpool",
        away_team_id="man_city",
        pitch=pitch,
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
        home_attacks_positive_x=True,
    )
    assert len(players) == 22
    assert len({p.player_id for p in players}) == 22
    home = [p for p in players if p.team_id == "liverpool"]
    away = [p for p in players if p.team_id == "man_city"]
    assert len(home) == 11
    assert len(away) == 11
    assert sum(1 for p in home if p.is_goalkeeper) == 1
    assert sum(1 for p in away if p.is_goalkeeper) == 1

    for player in home:
        assert pitch.is_in_own_half(player.position, TeamSide.HOME, True)
        assert not pitch.is_in_center_circle(player.position)
        assert player.facing_angle == pytest.approx(0.0)
    for player in away:
        assert pitch.is_in_own_half(player.position, TeamSide.AWAY, True)
        assert not pitch.is_in_center_circle(player.position)
        assert player.facing_angle == pytest.approx(math.pi)

    # Mirror chirality check: Home LB (left wing when attacking +x -> North)
    # faces Away RM (right wing when attacking -x -> North).
    home_lb = next(p for p in home if p.role == PlayerRole.LB)
    away_rm = next(p for p in away if p.role == PlayerRole.RM)
    assert home_lb.y == pytest.approx(away_rm.y)
    assert home_lb.y > 34.0

    # Second half swaps ends
    second_half_players = create_twenty_two_players(
        home_team_id="liverpool",
        away_team_id="man_city",
        pitch=pitch,
        home_attacks_positive_x=False,
    )
    home_2h = [p for p in second_half_players if p.team_id == "liverpool"]
    assert all(p.x > pitch.halfway_x and p.facing_angle == pytest.approx(math.pi) for p in home_2h)


def test_kickoff_world_state_and_player_clamping() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch)
    world = create_kickoff_world_state(
        match_id="m_001",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
        period=MatchPeriod.FIRST_HALF,
        taker_id="home_09",
    )
    assert world.play_phase == MatchPlayPhase.KICK_OFF
    assert world.ball.position == pitch.center
    assert world.ball.possession_state == BallPossessionState.DEAD
    assert world.restart is not None
    assert world.restart.team_id == "home"
    assert world.restart.taker_id == "home_09"

    # Second-half kick-off defaults to away team attacking +x
    players_2h = create_twenty_two_players("home", "away", pitch, home_attacks_positive_x=False)
    world_2h = create_kickoff_world_state(
        match_id="m_001",
        home_team_id="home",
        away_team_id="away",
        players=players_2h,
        pitch=pitch,
        period=MatchPeriod.SECOND_HALF,
    )
    assert world_2h.home_attacks_positive_x is False
    assert world_2h.restart is not None
    assert world_2h.restart.team_id == "away"

    # Reject defender inside center circle at kick-off
    bad_players = list(players)
    bad_players[15] = bad_players[15].model_copy(update={"x": 55.0, "y": 34.0})
    with pytest.raises(ValueError, match="center circle"):
        create_kickoff_world_state("m", "home", "away", tuple(bad_players), pitch)

    # Reject player in opponent half at kick-off
    bad_players_half = list(players)
    bad_players_half[5] = bad_players_half[5].model_copy(update={"x": 75.0, "y": 34.0})
    with pytest.raises(ValueError, match="own half"):
        create_kickoff_world_state("m", "home", "away", tuple(bad_players_half), pitch)

    # Clamp out-of-bounds player with player radius margin
    out_of_bounds = PlayerState(
        player_id="p_out", team_id="home", role=PlayerRole.RW, x=106.0, y=-2.0
    )
    clamped = clamp_player_to_pitch(out_of_bounds, pitch, margin_m=0.4)
    assert clamped.position == Position2D(x=104.6, y=0.4)
    assert clamp_player_to_pitch(clamped, pitch, margin_m=0.4) is clamped
