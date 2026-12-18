"""Canonical raw/ingested player, season, match, event, and provenance schemas (§6)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.coordinates import FiniteFloat
from simulation.player_state import PlayerRole


class DataProvenance(BaseModel):
    """Required §6.3 dataset provenance and license metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = Field(min_length=1)
    source_url_or_id: str = Field(min_length=1)
    retrieval_date: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    data_version: str = Field(min_length=1)
    license_reference: str = Field(min_length=1)
    transformation_version: str = Field(default="1.0.0", min_length=1)
    known_coverage_limitations: tuple[str, ...] = ()
    is_synthetic_test_fixture: bool = False


class PlayerIdentityRecord(BaseModel):
    """Canonical §6.1A player entity and positional metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    primary_position: str = Field(min_length=1)
    secondary_positions: tuple[str, ...] = ()
    canonical_role: PlayerRole
    preferred_foot: str | None = None
    height_cm: FiniteFloat | None = Field(default=None, gt=0.0)
    jersey_number: int | None = Field(default=None, ge=1, le=99)


class RawSeasonStatsRecord(BaseModel):
    """Canonical §6.1B season-level performance totals; unavailable fields remain None."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    minutes_played: FiniteFloat = Field(ge=0.0)
    appearances: int = Field(ge=0)
    starts: int = Field(ge=0)
    goals: int | None = Field(default=None, ge=0)
    assists: int | None = Field(default=None, ge=0)
    shots: int | None = Field(default=None, ge=0)
    shots_on_target: int | None = Field(default=None, ge=0)
    xg: FiniteFloat | None = Field(default=None, ge=0.0)
    xa: FiniteFloat | None = Field(default=None, ge=0.0)
    passes_attempted: int | None = Field(default=None, ge=0)
    passes_completed: int | None = Field(default=None, ge=0)
    progressive_passes: int | None = Field(default=None, ge=0)
    key_passes: int | None = Field(default=None, ge=0)
    crosses: int | None = Field(default=None, ge=0)
    dribbles_attempted: int | None = Field(default=None, ge=0)
    dribbles_completed: int | None = Field(default=None, ge=0)
    tackles: int | None = Field(default=None, ge=0)
    interceptions: int | None = Field(default=None, ge=0)
    pressures: int | None = Field(default=None, ge=0)
    aerial_duels: int | None = Field(default=None, ge=0)
    defensive_actions: int | None = Field(default=None, ge=0)
    fouls_committed: int | None = Field(default=None, ge=0)
    yellow_cards: int | None = Field(default=None, ge=0)
    red_cards: int | None = Field(default=None, ge=0)


class IngestedEventRecord(BaseModel):
    """Canonical §6.1C match event record normalized into pitch metre coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    match_id: str = Field(min_length=1)
    period: int = Field(ge=1)
    timestamp_seconds: FiniteFloat = Field(ge=0.0)
    player_id: str | None = None
    team_id: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    start_x_m: FiniteFloat | None = Field(default=None, ge=0.0, le=105.0)
    start_y_m: FiniteFloat | None = Field(default=None, ge=0.0, le=68.0)
    end_x_m: FiniteFloat | None = Field(default=None, ge=0.0, le=105.0)
    end_y_m: FiniteFloat | None = Field(default=None, ge=0.0, le=68.0)
    outcome: str | None = None
    under_pressure: bool = False
    body_part: str | None = None
    pass_type: str | None = None
    shot_outcome: str | None = None
    xg: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    related_event_ids: tuple[str, ...] = ()


class IngestedMatchRecord(BaseModel):
    """Match-level metadata and starting XI roster coverage record (§6.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    home_team_id: str = Field(min_length=1)
    home_team_name: str = Field(min_length=1)
    away_team_id: str = Field(min_length=1)
    away_team_name: str = Field(min_length=1)
    home_starting_xi: tuple[str, ...]
    away_starting_xi: tuple[str, ...]
    duration_seconds: FiniteFloat = Field(gt=0.0)
    event_count: int = Field(ge=0)


class IngestedDatasetBundle(BaseModel):
    """Complete transformed dataset produced by a provider ingestion adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provenance: DataProvenance
    matches: tuple[IngestedMatchRecord, ...]
    identities: tuple[PlayerIdentityRecord, ...]
    season_stats: tuple[RawSeasonStatsRecord, ...]
    events: tuple[IngestedEventRecord, ...]
