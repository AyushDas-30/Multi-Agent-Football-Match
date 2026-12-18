"""Shared zero-skew feature encoder for event examples and live AgentObservations (§11.3, §11.5)."""

from __future__ import annotations

import math

import numpy as np

from agents.observations import AgentObservation
from player_model.behaviour.schemas import (
    CoarseDecisionClass,
    ContextualBehaviourExample,
    PassDirectionBin,
    RiskTier,
)
from player_model.embeddings.conditioning import PlayerConditioningVector
from player_model.normalization.percentiles import role_group_for
from simulation.coordinates import (
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    world_to_attacking_frame,
)
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPeriod

FEATURE_SCHEMA_VERSION = "1.0.0"

ON_BALL_ACTION_CLASSES: tuple[CoarseDecisionClass, ...] = (
    CoarseDecisionClass.PASS,
    CoarseDecisionClass.DRIBBLE,
    CoarseDecisionClass.SHOOT,
    CoarseDecisionClass.CLEAR,
)
PASS_DIRECTION_CLASSES: tuple[PassDirectionBin, ...] = (
    PassDirectionBin.FORWARD,
    PassDirectionBin.SQUARE,
    PassDirectionBin.BACKWARD,
)
RISK_CLASSES: tuple[RiskTier, ...] = (
    RiskTier.LOW,
    RiskTier.MEDIUM,
    RiskTier.HIGH,
)

_CONDITIONING_FIELD_ORDER: tuple[str, ...] = (
    "passing",
    "playmaking",
    "dribbling",
    "finishing",
    "crossing",
    "tackling",
    "interception",
    "pressing_tendency",
    "defensive_awareness",
    "progression_involvement",
    "dribble_tendency",
    "forward_pass_tendency",
    "safe_pass_tendency",
    "shooting_tendency",
    "crossing_tendency",
    "risk_preference",
    "defensive_aggression",
    "ball_retention_tendency",
    "pace",
    "stamina_rating",
)

_SITUATIONAL_FEATURE_NAMES: tuple[str, ...] = (
    "start_x_norm",
    "start_y_norm",
    "abs_width_offset_norm",
    "distance_to_goal_norm",
    "cos_goal_angle",
    "sin_goal_angle",
    "in_defensive_third",
    "in_middle_third",
    "in_attacking_third",
    "under_pressure",
    "score_diff_scaled",
    "match_time_norm",
    "is_second_half",
    "role_gk",
    "role_def",
    "role_mid",
    "role_fwd",
)

IMITATION_FEATURE_NAMES: tuple[str, ...] = _SITUATIONAL_FEATURE_NAMES + _CONDITIONING_FIELD_ORDER


def _encode_feature_vector(
    *,
    att_x_m: float,
    att_y_m: float,
    pitch_length_m: float,
    pitch_width_m: float,
    under_pressure: bool,
    score_diff: int,
    timestamp_seconds: float,
    is_second_half: bool,
    role: PlayerRole,
    conditioning: PlayerConditioningVector,
) -> np.ndarray:
    mid_y = pitch_width_m / 2.0
    gx, gy = pitch_length_m, mid_y
    dx, dy = gx - att_x_m, gy - att_y_m
    dist_goal = math.hypot(dx, dy)
    ang_goal = math.atan2(dy, dx)
    third = pitch_length_m / 3.0
    group = role_group_for(role)
    situational = [
        max(0.0, min(1.0, att_x_m / pitch_length_m)),
        max(0.0, min(1.0, att_y_m / pitch_width_m)),
        max(0.0, min(1.0, abs(att_y_m - mid_y) / mid_y)),
        max(0.0, min(1.0, dist_goal / pitch_length_m)),
        math.cos(ang_goal),
        math.sin(ang_goal),
        1.0 if att_x_m < third else 0.0,
        1.0 if third <= att_x_m < 2.0 * third else 0.0,
        1.0 if att_x_m >= 2.0 * third else 0.0,
        1.0 if under_pressure else 0.0,
        max(-1.0, min(1.0, float(score_diff) / 3.0)),
        max(0.0, min(1.0, timestamp_seconds / 5400.0)),
        1.0 if is_second_half else 0.0,
        1.0 if group == "GK" else 0.0,
        1.0 if group == "DEF" else 0.0,
        1.0 if group == "MID" else 0.0,
        1.0 if group == "FWD" else 0.0,
    ]
    cond_vals = [float(getattr(conditioning, name)) for name in _CONDITIONING_FIELD_ORDER]
    return np.asarray(situational + cond_vals, dtype=np.float32)


def encode_example_features(
    example: ContextualBehaviourExample,
    conditioning: PlayerConditioningVector,
) -> np.ndarray:
    """Encode a historical ContextualBehaviourExample + z_i into the canonical 37-dim vector."""
    return _encode_feature_vector(
        att_x_m=example.start_x_m,
        att_y_m=example.start_y_m,
        pitch_length_m=PITCH_LENGTH_METERS,
        pitch_width_m=PITCH_WIDTH_METERS,
        under_pressure=example.under_pressure,
        score_diff=example.score_diff,
        timestamp_seconds=example.timestamp_seconds,
        is_second_half=example.period >= 2,
        role=example.canonical_role,
        conditioning=conditioning,
    )


def encode_observation_features(
    observation: AgentObservation,
    conditioning: PlayerConditioningVector,
    pitch: Pitch,
    *,
    pressure_radius_m: float = 4.5,
) -> np.ndarray:
    """Encode live AgentObservation + z_i identically to historical contextual training inputs."""
    att_pos = world_to_attacking_frame(
        observation.own_position,
        observation.attacks_positive_x,
        pitch.length_m,
        pitch.width_m,
    )
    under_pressure = bool(
        observation.nearby_defenders
        and observation.nearby_defenders[0].distance_m <= pressure_radius_m
    )
    is_home = observation.attacks_positive_x == observation.home_attacks_positive_x
    own_s = observation.home_score if is_home else observation.away_score
    opp_s = observation.away_score if is_home else observation.home_score
    return _encode_feature_vector(
        att_x_m=att_pos.x,
        att_y_m=att_pos.y,
        pitch_length_m=pitch.length_m,
        pitch_width_m=pitch.width_m,
        under_pressure=under_pressure,
        score_diff=own_s - opp_s,
        timestamp_seconds=min(5400.0, float(observation.match_minute) * 60.0),
        is_second_half=observation.period != MatchPeriod.FIRST_HALF,
        role=observation.role,
        conditioning=conditioning,
    )
