"""Role assignments, ball-relative anchors, presser selection, and spacing (§10.4)."""

from collections.abc import Mapping
from enum import Enum
import math

from pydantic import BaseModel, ConfigDict

from player_model.embeddings.conditioning import (
    PlayerConditioningVector,
    extract_conditioning_vector,
)
from player_model.profiles.schemas import PlayerProfile
from simulation.coordinates import (
    Position2D,
    attacking_frame_to_world,
    distance_2d,
    world_to_attacking_frame,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.world_state import MatchPlayPhase, WorldState
from tactics.formations import FormationName, FormationSlot, get_formation_template

DEFAULT_MIN_ROLE_SPACING_M = 7.0
_COVER_RADIUS_M = 28.0
_SUPPORT_RADIUS_M = 24.0


class RoleAssignmentKind(str, Enum):
    """High-level tactical role duty assigned by the team controller."""

    GOALKEEPER = "goalkeeper"
    PRESSER = "presser"
    COVER = "cover"
    SUPPORT = "support"
    HOLD_SHAPE = "hold_shape"


class PlayerRoleInstruction(BaseModel):
    """Role assignment and tactical anchor for one player."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str
    assignment: RoleAssignmentKind
    anchor_position: Position2D
    target_player_id: str | None = None


def estimate_arrival_time_seconds(player: PlayerState, target: Position2D) -> float:
    """Estimate time in seconds for player to reach target using speed and stamina."""
    dist = distance_2d(player.position, target)
    stamina_factor = 0.7 + 0.3 * (player.stamina / 100.0)
    effective_speed = max(1.0, player.movement_constraints.max_speed_mps * stamina_factor)
    return dist / effective_speed


def _presser_cost(
    player: PlayerState,
    target: Position2D,
    conditioning: PlayerConditioningVector | None,
) -> float:
    base_time = estimate_arrival_time_seconds(player, target)
    if conditioning is None:
        return base_time
    # Slight profile tie-breaker bias lets specialist pressers engage ahead of passive forwards.
    press_bonus = (conditioning.pressing_tendency - 0.5) * 0.45 + (
        conditioning.defensive_awareness - 0.5
    ) * 0.25
    return max(0.0, base_time - press_bonus)


def select_presser_by_arrival_time(
    team_players: tuple[PlayerState, ...],
    target: Position2D,
    player_profiles: Mapping[str, PlayerProfile] | None = None,
) -> PlayerState | None:
    """Select the nearest eligible outfield presser by shortest effective arrival time."""
    eligible = [
        p
        for p in team_players
        if p.availability == PlayerAvailability.AVAILABLE and p.role != PlayerRole.GK
    ]
    if not eligible:
        return None
    conditioning_by_id = (
        {
            p.player_id: extract_conditioning_vector(player_profiles.get(p.player_id), p.role)
            for p in eligible
            if p.player_id in player_profiles
        }
        if player_profiles
        else {}
    )
    return min(
        eligible,
        key=lambda p: (
            _presser_cost(p, target, conditioning_by_id.get(p.player_id)),
            p.player_id,
        ),
    )


def _match_slots_to_players(
    players: tuple[PlayerState, ...], formation: FormationName
) -> dict[str, FormationSlot]:
    template = get_formation_template(formation)
    ordered = sorted(
        players,
        key=lambda p: (0 if p.role == PlayerRole.GK else 1, p.player_id),
    )
    assignments: dict[str, FormationSlot] = {}
    used_slots: set[int] = set()

    # First pass: exact role match
    for player in ordered:
        for slot in template.slots:
            if slot.slot_index not in used_slots and slot.role == player.role:
                assignments[player.player_id] = slot
                used_slots.add(slot.slot_index)
                break

    # Second pass: fallback to remaining slots
    remaining_slots = [s for s in template.slots if s.slot_index not in used_slots]
    for player in ordered:
        if player.player_id not in assignments and remaining_slots:
            assignments[player.player_id] = remaining_slots.pop(0)
    return assignments


def _phase_shifted_anchor(
    slot: FormationSlot,
    world: WorldState,
    attacks_positive_x: bool,
    team_in_possession: bool,
    defensive_line: float,
    attacking_width: float,
    defensive_compactness: float,
    pitch: Pitch,
    conditioning: PlayerConditioningVector | None = None,
) -> Position2D:
    base_x = slot.x_ratio * pitch.length_m
    base_y = slot.y_ratio * pitch.width_m
    ball_att = world_to_attacking_frame(
        world.ball.position, attacks_positive_x, pitch.length_m, pitch.width_m
    )
    if slot.role == PlayerRole.GK:
        gk_x = base_x + ball_att.x * 0.08 + (defensive_line - 0.5) * 6.0
        gk_cap = max(2.2, min(13.5, ball_att.x * 0.22))
        att_pos = Position2D(x=min(gk_cap, max(1.8, gk_x)), y=base_y)
        return attacking_frame_to_world(att_pos, attacks_positive_x, pitch.length_m, pitch.width_m)

    line_shift = (defensive_line - 0.5) * 20.0
    possession_shift = 8.0 if team_in_possession else -4.0
    recovery_shift = 0.0
    profile_shift = 0.0
    if world.play_phase != MatchPlayPhase.LIVE:
        possession_shift = 0.0
    else:
        if not team_in_possession and ball_att.x < pitch.halfway_x * 0.85:
            recovery_shift = -3.5
        if conditioning is not None:
            profile_shift = (
                (conditioning.progression_involvement - 0.5) * 6.0
                if team_in_possession
                else -(conditioning.defensive_awareness - 0.5) * 4.0
            )
    ball_shift = (ball_att.x - pitch.halfway_x) * 0.45
    compact_x = pitch.halfway_x + (base_x - pitch.halfway_x) * (
        1.15 - 0.35 * defensive_compactness
    )
    target_x = compact_x + line_shift + ball_shift + possession_shift + recovery_shift + profile_shift
    # Keep outfield defensive block ahead of the goalkeeper line when the ball enters our half.
    if not team_in_possession and world.play_phase == MatchPlayPhase.LIVE:
        min_block_x = max(5.5, min(10.0, ball_att.x * 0.40))
        target_x = max(min_block_x, target_x)
    width_scale = 0.65 + 0.55 * attacking_width
    if not team_in_possession and world.play_phase == MatchPlayPhase.LIVE:
        width_scale *= 1.0 - 0.22 * defensive_compactness
    target_y = (pitch.width_m / 2.0) + (base_y - pitch.width_m / 2.0) * width_scale

    world_pos = attacking_frame_to_world(
        Position2D(x=target_x, y=target_y),
        attacks_positive_x,
        pitch.length_m,
        pitch.width_m,
    )
    return pitch.clamp_position(world_pos, margin_m=1.5)


def _separate_anchor_pair(
    first: list[float], second: list[float], min_spacing_m: float
) -> bool:
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    dist = math.hypot(dx, dy)
    if dist >= min_spacing_m - 1e-6:
        return False
    nx, ny = (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 1.0)
    push = 0.5 * (min_spacing_m - dist)
    first[0] -= push * nx
    first[1] -= push * ny
    second[0] += push * nx
    second[1] += push * ny
    return True


def enforce_minimum_anchor_spacing(
    anchors: dict[str, Position2D],
    pitch: Pitch,
    min_spacing_m: float = DEFAULT_MIN_ROLE_SPACING_M,
) -> dict[str, Position2D]:
    """Separate outfield tactical anchors deterministically to maintain min spacing."""
    ids = sorted(anchors.keys())
    coords = {pid: [anchors[pid].x, anchors[pid].y] for pid in ids}
    # Iterate until all pairwise overlaps converge or a bounded cap is reached.
    for _ in range(20):
        moved = False
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if _separate_anchor_pair(coords[ids[i]], coords[ids[j]], min_spacing_m):
                    moved = True
        if not moved:
            break
    return {
        pid: pitch.clamp_position(Position2D(x=coords[pid][0], y=coords[pid][1]), margin_m=1.5)
        for pid in ids
    }


def _classify_role_duty(
    player: PlayerState,
    anchor: Position2D,
    ball_pos: Position2D,
    team_in_possession: bool,
    presser_id: str | None,
    conditioning: PlayerConditioningVector | None = None,
) -> RoleAssignmentKind:
    if player.role == PlayerRole.GK:
        return RoleAssignmentKind.GOALKEEPER
    if player.player_id == presser_id:
        return RoleAssignmentKind.PRESSER
    if team_in_possession:
        support_radius = (
            _SUPPORT_RADIUS_M * (0.85 + 0.30 * conditioning.progression_involvement)
            if conditioning is not None
            else _SUPPORT_RADIUS_M
        )
        if distance_2d(anchor, ball_pos) <= support_radius:
            return RoleAssignmentKind.SUPPORT
        return RoleAssignmentKind.HOLD_SHAPE
    cover_radius = (
        _COVER_RADIUS_M * (0.85 + 0.30 * conditioning.defensive_awareness)
        if conditioning is not None
        else _COVER_RADIUS_M
    )
    if distance_2d(anchor, ball_pos) <= cover_radius:
        return RoleAssignmentKind.COVER
    return RoleAssignmentKind.HOLD_SHAPE


def _compute_spaced_anchors(
    team_players: tuple[PlayerState, ...],
    world: WorldState,
    team_id: str,
    formation: FormationName,
    team_in_possession: bool,
    defensive_line: float,
    attacking_width: float,
    defensive_compactness: float,
    pitch: Pitch,
    min_spacing_m: float,
    conditioning_by_id: dict[str, PlayerConditioningVector],
) -> dict[str, Position2D]:
    attacks_pos = world.team_attacks_positive_x(team_id)
    slot_map = _match_slots_to_players(team_players, formation)
    roles_by_id = {player.player_id: player.role for player in team_players}
    raw_anchors = {
        p.player_id: _phase_shifted_anchor(
            slot_map[p.player_id],
            world,
            attacks_pos,
            team_in_possession,
            defensive_line,
            attacking_width,
            defensive_compactness,
            pitch,
            conditioning=conditioning_by_id.get(p.player_id),
        )
        for p in team_players
        if p.player_id in slot_map
    }
    outfield_anchors = {
        pid: pos for pid, pos in raw_anchors.items() if roles_by_id[pid] != PlayerRole.GK
    }
    spaced_outfield = enforce_minimum_anchor_spacing(outfield_anchors, pitch, min_spacing_m)
    return {**raw_anchors, **spaced_outfield}


def assign_team_role_instructions(
    world: WorldState,
    team_id: str,
    formation: FormationName,
    defensive_line: float,
    attacking_width: float,
    defensive_compactness: float,
    pitch: Pitch,
    min_spacing_m: float = DEFAULT_MIN_ROLE_SPACING_M,
    player_profiles: Mapping[str, PlayerProfile] | None = None,
) -> dict[str, PlayerRoleInstruction]:
    """Assign spaced formation anchors and profile-aware presser/cover/support duties."""
    team_players = tuple(
        p for p in world.players_for_team(team_id) if p.availability == PlayerAvailability.AVAILABLE
    )
    if not team_players:
        return {}
    conditioning_by_id = (
        {
            p.player_id: extract_conditioning_vector(player_profiles[p.player_id], p.role)
            for p in team_players
            if p.player_id in player_profiles
        }
        if player_profiles
        else {}
    )
    owner = world.get_player(world.ball.owner_id) if world.ball.owner_id else None
    team_in_possession = owner is not None and owner.team_id == team_id
    final_anchors = _compute_spaced_anchors(
        team_players,
        world,
        team_id,
        formation,
        team_in_possession,
        defensive_line,
        attacking_width,
        defensive_compactness,
        pitch,
        min_spacing_m,
        conditioning_by_id,
    )
    presser = (
        None
        if team_in_possession
        else select_presser_by_arrival_time(
            team_players, world.ball.position, player_profiles=player_profiles
        )
    )
    presser_id = presser.player_id if presser is not None else None
    press_target = owner.player_id if owner is not None and owner.team_id != team_id else None

    return {
        p.player_id: PlayerRoleInstruction(
            player_id=p.player_id,
            assignment=_classify_role_duty(
                p,
                final_anchors.get(p.player_id, p.position),
                world.ball.position,
                team_in_possession,
                presser_id,
                conditioning=conditioning_by_id.get(p.player_id),
            ),
            anchor_position=final_anchors.get(p.player_id, p.position),
            target_player_id=press_target if p.player_id == presser_id else None,
        )
        for p in team_players
    }
