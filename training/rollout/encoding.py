"""Local observation (o_i, z_i, c_i) and centralized global state encoders (§11.4, §11.5)."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from agents.observations import AgentObservation
from player_model.embeddings.conditioning import PlayerConditioningVector
from simulation.ball_state import BallPossessionState
from simulation.coordinates import (
    Position2D,
    world_to_attacking_frame,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState
from tactics.instructions import BuildUpStyle, TacticalMode, TeamInstruction
from tactics.roles import RoleAssignmentKind
from training.imitation.features import (
    IMITATION_FEATURE_NAMES,
    encode_observation_features,
)

_EXTRA_LOCAL_OBS_NAMES: tuple[str, ...] = (
    "rel_ball_x_norm",
    "rel_ball_y_norm",
    "ball_speed_norm",
    "has_ball",
    "team_has_ball",
    "opp_has_ball",
    "ball_is_free",
    "is_live_phase",
    "nearest_mate_rel_x",
    "nearest_mate_rel_y",
    "nearest_opp_dist_norm",
    "stamina_norm",
    "instr_defensive_line",
    "instr_pressing_intensity",
    "instr_attacking_width",
    "instr_defensive_compactness",
    "instr_mode_high_press",
    "instr_mode_low_block",
    "instr_build_up_direct",
    "role_is_presser",
    "role_is_support",
    "role_is_cover",
)

AGENT_OBS_NAMES: tuple[str, ...] = IMITATION_FEATURE_NAMES + _EXTRA_LOCAL_OBS_NAMES
AGENT_OBS_DIM: int = len(AGENT_OBS_NAMES)
GLOBAL_STATE_DIM: int = 11 + 8 + (22 * 7)


def _clip_unit(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _encode_ball_and_neighbors(
    observation: AgentObservation,
    pitch: Pitch,
    att_own: Position2D,
) -> list[float]:
    sign = 1.0 if observation.attacks_positive_x else -1.0
    if observation.ball is not None:
        ball_att = world_to_attacking_frame(
            observation.ball.position,
            observation.attacks_positive_x,
            pitch.length_m,
            pitch.width_m,
        )
        rel_bx = _clip_unit((ball_att.x - att_own.x) / pitch.length_m)
        rel_by = _clip_unit((ball_att.y - att_own.y) / pitch.width_m)
        speed = math.hypot(observation.ball.velocity.vx, observation.ball.velocity.vy)
        bspeed = min(1.0, speed / 35.0)
        owner_id = observation.ball.owner_id
        teammate_ids = {p.player_id for p in observation.teammates}
        team_ball = 1.0 if (observation.has_ball or (owner_id in teammate_ids)) else 0.0
        opp_ball = (
            1.0
            if (observation.ball.possession_state == BallPossessionState.CONTROLLED and team_ball == 0.0)
            else 0.0
        )
        free_ball = 1.0 if observation.ball.possession_state != BallPossessionState.CONTROLLED else 0.0
    else:
        rel_bx, rel_by, bspeed, team_ball, opp_ball, free_ball = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    mate_dx, mate_dy = 0.0, 0.0
    if observation.teammates:
        nearest_mate = observation.teammates[0]
        mate_dx = _clip_unit(sign * (nearest_mate.position.x - observation.own_position.x) / pitch.length_m)
        mate_dy = _clip_unit(sign * (nearest_mate.position.y - observation.own_position.y) / pitch.width_m)

    opp_dist = (
        min(1.0, observation.nearby_defenders[0].distance_m / 15.0)
        if observation.nearby_defenders
        else 1.0
    )
    return [
        rel_bx,
        rel_by,
        bspeed,
        1.0 if observation.has_ball else 0.0,
        team_ball,
        opp_ball,
        free_ball,
        1.0 if observation.play_phase == MatchPlayPhase.LIVE else 0.0,
        mate_dx,
        mate_dy,
        opp_dist,
        max(0.0, min(1.0, observation.stamina / 100.0)),
    ]


def _encode_instruction_block(
    observation: AgentObservation,
    instruction: TeamInstruction,
) -> list[float]:
    role_instr = instruction.role_assignments.get(observation.player_id)
    assignment = role_instr.assignment if role_instr is not None else None
    return [
        float(instruction.defensive_line),
        float(instruction.pressing_intensity),
        float(instruction.attacking_width),
        float(instruction.defensive_compactness),
        1.0 if instruction.mode == TacticalMode.HIGH_PRESS else 0.0,
        1.0 if instruction.mode == TacticalMode.LOW_BLOCK else 0.0,
        1.0 if instruction.build_up == BuildUpStyle.DIRECT else 0.0,
        1.0 if assignment == RoleAssignmentKind.PRESSER else 0.0,
        1.0 if assignment == RoleAssignmentKind.SUPPORT else 0.0,
        1.0 if assignment == RoleAssignmentKind.COVER else 0.0,
    ]


def encode_multi_agent_observation(
    observation: AgentObservation,
    conditioning: PlayerConditioningVector,
    instruction: TeamInstruction,
    pitch: Pitch,
    *,
    pressure_radius_m: float = 4.5,
) -> np.ndarray:
    """Encode (o_i, z_i, c_i) into fixed AGENT_OBS_DIM float32 tensor in [-1, 1]."""
    base_vec = encode_observation_features(
        observation,
        conditioning,
        pitch,
        pressure_radius_m=pressure_radius_m,
    )
    att_own = world_to_attacking_frame(
        observation.own_position,
        observation.attacks_positive_x,
        pitch.length_m,
        pitch.width_m,
    )
    extra = _encode_ball_and_neighbors(observation, pitch, att_own) + _encode_instruction_block(
        observation, instruction
    )
    return np.concatenate([base_vec, np.asarray(extra, dtype=np.float32)]).astype(np.float32)


def _encode_team_instruction_global(instruction: TeamInstruction) -> list[float]:
    return [
        float(instruction.defensive_line),
        float(instruction.pressing_intensity),
        float(instruction.attacking_width),
        float(instruction.defensive_compactness),
    ]


def _encode_global_player_slot(
    player: PlayerState,
    world: WorldState,
    pitch: Pitch,
) -> list[float]:
    has_ball = 1.0 if world.ball.owner_id == player.player_id else 0.0
    return [
        max(0.0, min(1.0, player.x / pitch.length_m)),
        max(0.0, min(1.0, player.y / pitch.width_m)),
        _clip_unit(player.vx / 12.0),
        _clip_unit(player.vy / 12.0),
        max(0.0, min(1.0, player.stamina / 100.0)),
        has_ball,
        1.0 if player.role == PlayerRole.GK else 0.0,
    ]


def encode_global_state(
    world: WorldState,
    instructions: Mapping[str, TeamInstruction],
    pitch: Pitch,
) -> np.ndarray:
    """Encode centralized CTDE critic global state of fixed shape (GLOBAL_STATE_DIM,)."""
    owner = world.get_player(world.ball.owner_id) if world.ball.owner_id is not None else None
    home_instr = instructions.get(world.home_team_id, TeamInstruction())
    away_instr = instructions.get(world.away_team_id, TeamInstruction())

    header = [
        max(0.0, min(1.0, world.ball.x / pitch.length_m)),
        max(0.0, min(1.0, world.ball.y / pitch.width_m)),
        min(1.0, world.ball.height / 6.0),
        _clip_unit(world.ball.vx / 35.0),
        _clip_unit(world.ball.vy / 35.0),
        1.0 if (owner is not None and owner.team_id == world.home_team_id) else 0.0,
        1.0 if (owner is not None and owner.team_id == world.away_team_id) else 0.0,
        1.0 if world.play_phase == MatchPlayPhase.LIVE else 0.0,
        1.0 if world.clock.period == MatchPeriod.SECOND_HALF else 0.0,
        min(1.0, world.simulation_time_seconds / max(1.0, world.clock.nominal_half_seconds * 2.0)),
        _clip_unit(float(world.home_score - world.away_score) / 5.0),
    ]
    tactical = _encode_team_instruction_global(home_instr) + _encode_team_instruction_global(
        away_instr
    )
    ordered_players = sorted(
        world.players,
        key=lambda p: (0 if p.team_id == world.home_team_id else 1, p.player_id),
    )
    slots: list[float] = []
    for p in ordered_players[:22]:
        slots.extend(_encode_global_player_slot(p, world, pitch))
    while len(slots) < 22 * 7:
        slots.extend([0.0] * 7)
    return np.asarray(header + tactical + slots, dtype=np.float32)
