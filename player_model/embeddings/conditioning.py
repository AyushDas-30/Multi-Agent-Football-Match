"""Player conditioning vector bridging PlayerProfile into policy inputs (§8, §11.5)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.normalization.percentiles import role_group_for
from player_model.profiles.schemas import PlayerProfile
from simulation.coordinates import FiniteFloat
from simulation.player_state import PlayerRole

_NEUTRAL_PRIOR = 0.50

_ROLE_DEFAULT_METRICS: dict[str, dict[str, float]] = {
    "GK": {
        "passing": 0.45,
        "playmaking": 0.25,
        "dribbling": 0.20,
        "finishing": 0.10,
        "crossing": 0.15,
        "tackling": 0.35,
        "interception": 0.50,
        "pressing_tendency": 0.20,
        "defensive_awareness": 0.72,
        "progression_involvement": 0.30,
        "dribble_tendency": 0.15,
        "forward_pass_tendency": 0.55,
        "safe_pass_tendency": 0.70,
        "shooting_tendency": 0.05,
        "crossing_tendency": 0.10,
        "risk_preference": 0.25,
        "defensive_aggression": 0.30,
        "ball_retention_tendency": 0.72,
        "pace": 0.45,
        "stamina_rating": 0.65,
    },
    "DEF": {
        "passing": 0.55,
        "playmaking": 0.42,
        "dribbling": 0.42,
        "finishing": 0.25,
        "crossing": 0.45,
        "tackling": 0.72,
        "interception": 0.72,
        "pressing_tendency": 0.55,
        "defensive_awareness": 0.74,
        "progression_involvement": 0.48,
        "dribble_tendency": 0.35,
        "forward_pass_tendency": 0.52,
        "safe_pass_tendency": 0.62,
        "shooting_tendency": 0.20,
        "crossing_tendency": 0.40,
        "risk_preference": 0.38,
        "defensive_aggression": 0.62,
        "ball_retention_tendency": 0.64,
        "pace": 0.68,
        "stamina_rating": 0.74,
    },
    "MID": {
        "passing": 0.66,
        "playmaking": 0.65,
        "dribbling": 0.58,
        "finishing": 0.45,
        "crossing": 0.52,
        "tackling": 0.55,
        "interception": 0.55,
        "pressing_tendency": 0.60,
        "defensive_awareness": 0.56,
        "progression_involvement": 0.65,
        "dribble_tendency": 0.52,
        "forward_pass_tendency": 0.56,
        "safe_pass_tendency": 0.55,
        "shooting_tendency": 0.42,
        "crossing_tendency": 0.48,
        "risk_preference": 0.52,
        "defensive_aggression": 0.52,
        "ball_retention_tendency": 0.60,
        "pace": 0.68,
        "stamina_rating": 0.80,
    },
    "FWD": {
        "passing": 0.56,
        "playmaking": 0.58,
        "dribbling": 0.68,
        "finishing": 0.72,
        "crossing": 0.58,
        "tackling": 0.30,
        "interception": 0.30,
        "pressing_tendency": 0.56,
        "defensive_awareness": 0.32,
        "progression_involvement": 0.56,
        "dribble_tendency": 0.68,
        "forward_pass_tendency": 0.54,
        "safe_pass_tendency": 0.42,
        "shooting_tendency": 0.74,
        "crossing_tendency": 0.52,
        "risk_preference": 0.64,
        "defensive_aggression": 0.36,
        "ball_retention_tendency": 0.46,
        "pace": 0.78,
        "stamina_rating": 0.72,
    },
}


class PlayerConditioningVector(BaseModel):
    """Normalized [0, 1] conditioning input z_i separating sourced vs default traits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str | None = None
    canonical_role: PlayerRole
    passing: FiniteFloat = Field(ge=0.0, le=1.0)
    playmaking: FiniteFloat = Field(ge=0.0, le=1.0)
    dribbling: FiniteFloat = Field(ge=0.0, le=1.0)
    finishing: FiniteFloat = Field(ge=0.0, le=1.0)
    crossing: FiniteFloat = Field(ge=0.0, le=1.0)
    tackling: FiniteFloat = Field(ge=0.0, le=1.0)
    interception: FiniteFloat = Field(ge=0.0, le=1.0)
    pressing_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    defensive_awareness: FiniteFloat = Field(ge=0.0, le=1.0)
    progression_involvement: FiniteFloat = Field(ge=0.0, le=1.0)
    dribble_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    forward_pass_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    safe_pass_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    shooting_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    crossing_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    risk_preference: FiniteFloat = Field(ge=0.0, le=1.0)
    defensive_aggression: FiniteFloat = Field(ge=0.0, le=1.0)
    ball_retention_tendency: FiniteFloat = Field(ge=0.0, le=1.0)
    pace: FiniteFloat = Field(ge=0.0, le=1.0)
    stamina_rating: FiniteFloat = Field(ge=0.0, le=1.0)
    sourced_fields: tuple[str, ...] = ()
    defaulted_fields: tuple[str, ...] = ()
    profile_version: str = "role_default"
    behaviour_mode: str = "role_default"


def _resolve_field(
    name: str,
    sourced: dict[str, float | None],
    role_defaults: dict[str, float],
    sourced_list: list[str],
    defaulted_list: list[str],
) -> float:
    raw = sourced.get(name)
    if raw is not None:
        sourced_list.append(name)
        return max(0.0, min(1.0, float(raw)))
    defaulted_list.append(name)
    return max(0.0, min(1.0, role_defaults.get(name, _NEUTRAL_PRIOR)))


def _resolve_conditioning_mode(
    profile: PlayerProfile | None,
    behaviour_profile: PlayerBehaviouralProfile | None,
    include_behaviour: bool,
) -> str:
    if not include_behaviour:
        return "stats_only"
    if behaviour_profile is not None:
        return "stats_plus_event_behaviour"
    if profile is not None:
        return "profile_only"
    return "role_default"


def _populate_profile_sources(profile: PlayerProfile, include_behaviour: bool) -> dict[str, float | None]:
    """Collect profile metrics with explicit canonical aliases while keeping missing values None."""
    sourced_map: dict[str, float | None] = {}
    sourced_map.update(profile.technical)
    if profile.defensive:
        for key, val in profile.defensive.items():
            if sourced_map.get(key) is None and val is not None:
                sourced_map[key] = val
    sourced_map.update(profile.physical)
    sourced_map.update(profile.tactical)
    if sourced_map.get("finishing") is None and profile.technical.get("shooting") is not None:
        sourced_map["finishing"] = profile.technical["shooting"]
    if sourced_map.get("tackling") is None and profile.technical.get("defending") is not None:
        sourced_map["tackling"] = profile.technical["defending"]
    stamina_src = profile.physical.get("stamina_proxy")
    if stamina_src is None:
        stamina_src = profile.physical.get("stamina")
    sourced_map["stamina_rating"] = stamina_src
    if include_behaviour:
        sourced_map.update(profile.behaviour)
    return sourced_map


def extract_conditioning_vector(
    profile: PlayerProfile | None,
    role: PlayerRole,
    *,
    behaviour_profile: PlayerBehaviouralProfile | None = None,
    include_behaviour: bool = True,
) -> PlayerConditioningVector:
    """Build PlayerConditioningVector from stats profiles, optional event behaviour, and role defaults."""
    resolved_role = (
        profile.canonical_role
        if profile is not None
        else (behaviour_profile.canonical_role if behaviour_profile is not None else role)
    )
    group = role_group_for(resolved_role)
    base_defaults = dict(_ROLE_DEFAULT_METRICS[group])
    mode = _resolve_conditioning_mode(profile, behaviour_profile, include_behaviour)
    if profile is None and (behaviour_profile is None or not include_behaviour):
        return PlayerConditioningVector(
            canonical_role=role,
            defaulted_fields=tuple(sorted(base_defaults.keys())),
            behaviour_mode=mode,
            **base_defaults,
        )

    merged_defaults = (
        {**base_defaults, **profile.role_policy_defaults}
        if profile is not None
        else base_defaults
    )
    sourced_map = _populate_profile_sources(profile, include_behaviour) if profile is not None else {}
    if behaviour_profile is not None and include_behaviour:
        for key, val in behaviour_profile.normalized_tendencies.items():
            if val is not None:
                sourced_map[key] = val

    sourced_fields: list[str] = []
    defaulted_fields: list[str] = []
    resolved = {
        field_name: _resolve_field(
            field_name, sourced_map, merged_defaults, sourced_fields, defaulted_fields
        )
        for field_name in base_defaults
    }
    return PlayerConditioningVector(
        player_id=(
            profile.player_id
            if profile is not None
            else (behaviour_profile.player_id if behaviour_profile is not None else None)
        ),
        canonical_role=resolved_role,
        sourced_fields=tuple(sorted(sourced_fields)),
        defaulted_fields=tuple(sorted(defaulted_fields)),
        profile_version=profile.profile_version if profile is not None else "event_behaviour_1.0",
        behaviour_mode=mode,
        **resolved,
    )
