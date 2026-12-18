"""Shared kick-off taker selection and second-half restart helpers."""

from __future__ import annotations

from simulation.actions.execution import clear_pending_actions
from simulation.coordinates import distance_2d
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.rules.periods import ClockUpdateResult, start_second_half
from simulation.world_state import WorldState
from tactics.formations import FormationName, create_twenty_two_players


def pick_kickoff_taker(
    players: tuple[PlayerState, ...],
    team_id: str,
    pitch: Pitch,
) -> PlayerState:
    """Choose the deterministic kick-off taker for a team, preferring strikers."""
    eligible = [
        player
        for player in players
        if player.team_id == team_id
        and player.availability == PlayerAvailability.AVAILABLE
        and player.role != PlayerRole.GK
    ]
    if not eligible:
        raise ValueError(f"Team {team_id!r} has no available outfield player for kick-off.")
    return min(
        eligible,
        key=lambda p: (
            0 if p.role == PlayerRole.ST else 1,
            distance_2d(p.position, pitch.center),
            p.player_id,
        ),
    )


def place_kickoff_taker_at_center(
    players: tuple[PlayerState, ...],
    taker_id: str,
    pitch: Pitch,
) -> tuple[PlayerState, ...]:
    """Place the designated kick-off taker on the center spot with zero velocity."""
    return tuple(
        player.model_copy(update={"x": pitch.center.x, "y": pitch.center.y, "vx": 0.0, "vy": 0.0})
        if player.player_id == taker_id
        else player
        for player in players
    )


def _align_team_to_formation(
    existing_team: tuple[PlayerState, ...],
    template_team: tuple[PlayerState, ...],
) -> list[PlayerState]:
    aligned: list[PlayerState] = []
    for player, slot_template in zip(existing_team, template_team, strict=True):
        if player.availability != PlayerAvailability.AVAILABLE:
            aligned.append(player.model_copy(update={"vx": 0.0, "vy": 0.0}))
            continue
        aligned.append(
            player.model_copy(
                update={
                    "x": slot_template.x,
                    "y": slot_template.y,
                    "vx": 0.0,
                    "vy": 0.0,
                    "facing_angle": slot_template.facing_angle,
                }
            )
        )
    return aligned


def prepare_second_half_world(
    world: WorldState,
    pitch: Pitch,
    home_formation: FormationName,
    away_formation: FormationName,
    stoppage_time_seconds: float = 0.0,
) -> ClockUpdateResult:
    """Reset players to second-half ends, keep stamina, and set Away kick-off."""
    template_players = create_twenty_two_players(
        home_team_id=world.home_team_id,
        away_team_id=world.away_team_id,
        pitch=pitch,
        home_formation=home_formation,
        away_formation=away_formation,
        home_attacks_positive_x=False,
    )
    home_existing = world.players_for_team(world.home_team_id)
    away_existing = world.players_for_team(world.away_team_id)
    home_template = tuple(p for p in template_players if p.team_id == world.home_team_id)
    away_template = tuple(p for p in template_players if p.team_id == world.away_team_id)

    reset_players = clear_pending_actions(
        tuple(
            _align_team_to_formation(home_existing, home_template)
            + _align_team_to_formation(away_existing, away_template)
        )
    )
    taker = pick_kickoff_taker(reset_players, world.away_team_id, pitch)
    positioned = place_kickoff_taker_at_center(reset_players, taker.player_id, pitch)
    updated = world.model_copy(update={"players": positioned})
    return start_second_half(
        updated,
        pitch=pitch,
        taker_id=taker.player_id,
        stoppage_time_seconds=stoppage_time_seconds,
    )
