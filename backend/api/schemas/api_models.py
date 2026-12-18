"""Pydantic API schemas for REST endpoints and WebSocket match streaming (§17.1)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from simulation.coordinates import FiniteFloat
from simulation.events.schemas import MatchEvent
from simulation.player_state import PlayerRole
from simulation.world_state import WorldState
from tactics.formations import FormationName
from tactics.instructions import TeamInstruction


class PolicyChoice(str, Enum):
    """Selectable match agent policy families in desktop & API match setup."""

    UTILITY = "utility"
    BASELINE = "baseline"


class MatchStatus(str, Enum):
    """Lifecycle status of an API-managed interactive or headless match session."""

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    FULL_TIME = "full_time"


class TeamSummary(BaseModel):
    """Club catalog entry returned by GET /teams."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    player_count: int = Field(ge=0)
    source: str = Field(default="profiles", min_length=1)


class PlayerSummary(BaseModel):
    """Concise player record returned by team/player listings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    position: str = Field(min_length=1)
    canonical_role: PlayerRole
    minutes_played: FiniteFloat = Field(ge=0.0)
    sample_confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    is_baseline: bool = False


class PlayerSeasonSummary(BaseModel):
    """Single season entry returned by GET /players/{player_id}/seasons."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    position: str = Field(min_length=1)
    canonical_role: PlayerRole
    minutes_played: FiniteFloat = Field(ge=0.0)
    sample_confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    raw_statistics: RawSeasonStatsRecord | None = None


class PlayerDetailResponse(BaseModel):
    """Detailed player profile returned by GET /players/{player_id}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: PlayerSummary
    technical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    physical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    tactical: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    behaviour: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    attributes: dict[str, FiniteFloat] = Field(default_factory=dict)
    missing_fields: tuple[str, ...] = ()
    proxy_fields: tuple[str, ...] = ()
    data_provenance: DataProvenance | None = None


class CompetitionSummary(BaseModel):
    """Competition metadata entry returned by GET /competitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str = Field(min_length=1)
    seasons: tuple[str, ...] = ()
    team_count: int = Field(ge=0)
    player_count: int = Field(ge=0)


class SeasonSummary(BaseModel):
    """Season metadata entry returned by GET /seasons."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str = Field(min_length=1)
    season: str = Field(min_length=1)
    team_count: int = Field(ge=0)
    player_count: int = Field(ge=0)


class TeamLineupSelection(BaseModel):
    """Team choice, formation, and optional 11 ordered player IDs for preview/creation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str = Field(min_length=1)
    formation: FormationName = FormationName.FOUR_THREE_THREE
    player_ids: tuple[str, ...] = ()


class LineupPreviewPlayer(BaseModel):
    """Projected formation slot assignment returned by POST /matches/preview."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_index: int = Field(ge=0, le=10)
    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team_id: str = Field(min_length=1)
    role: PlayerRole
    x: FiniteFloat
    y: FiniteFloat


class MatchPreviewRequest(BaseModel):
    """Payload validating two clubs, lineups, and tactical configurations before kickoff."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str | None = None
    season: str | None = None
    home: TeamLineupSelection
    away: TeamLineupSelection
    home_tactics: TeamInstruction = Field(default_factory=TeamInstruction)
    away_tactics: TeamInstruction = Field(default_factory=TeamInstruction)


class MatchPreviewResponse(BaseModel):
    """Validation outcome and projected 22-player kickoff layout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    errors: tuple[str, ...] = ()
    home_team_name: str = ""
    away_team_name: str = ""
    home_slots: tuple[LineupPreviewPlayer, ...] = ()
    away_slots: tuple[LineupPreviewPlayer, ...] = ()


class MatchCreateRequest(BaseModel):
    """Payload instantiating a live/steppable or auto-running simulated match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str | None = None
    seed: int = 42
    nominal_half_seconds: FiniteFloat = Field(default=60.0, gt=2.0)
    max_ticks: int = Field(default=2400, ge=10)
    policy_variant: PolicyChoice = PolicyChoice.UTILITY
    use_tactical_controllers: bool = True
    competition: str | None = None
    season: str | None = None
    home: TeamLineupSelection = Field(default_factory=lambda: TeamLineupSelection(team_id="home"))
    away: TeamLineupSelection = Field(default_factory=lambda: TeamLineupSelection(team_id="away"))
    home_tactics: TeamInstruction = Field(default_factory=TeamInstruction)
    away_tactics: TeamInstruction = Field(default_factory=TeamInstruction)
    auto_start: bool = False


class MatchStepRequest(BaseModel):
    """Explicit tick advance request for synchronous/headless stepping."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticks: int = Field(default=1, ge=1, le=600)


class MatchTacticsUpdateRequest(BaseModel):
    """Live mid-match tactical update for home and/or away team."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    home_tactics: TeamInstruction | None = None
    away_tactics: TeamInstruction | None = None


class TeamMatchStatsSummary(BaseModel):
    """Aggregate live or post-match team statistics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str
    team_name: str
    score: int = Field(ge=0)
    possession_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    passes_attempted: int = Field(ge=0)
    passes_completed: int = Field(ge=0)
    shots: int = Field(ge=0)
    shots_on_target: int = Field(ge=0)
    fouls: int = Field(ge=0)
    yellow_cards: int = Field(ge=0)
    red_cards: int = Field(ge=0)
    offsides: int = Field(ge=0)
    substitutions: int = Field(ge=0)


class PlayerMatchStatsSummary(BaseModel):
    """Per-player live or post-match contribution breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    player_id: str
    player_name: str
    team_id: str
    role: PlayerRole
    stamina: FiniteFloat
    passes: int = Field(ge=0)
    shots: int = Field(ge=0)
    goals: int = Field(ge=0)
    tackles: int = Field(ge=0)
    fouls: int = Field(ge=0)
    yellow_cards: int = Field(ge=0)
    red_card: bool = False


class MatchStatisticsResponse(BaseModel):
    """Complete team and individual match statistics returned by GET /matches/{id}/statistics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str
    tick: int = Field(ge=0)
    sequence_number: int = Field(ge=0)
    status: MatchStatus
    home_stats: TeamMatchStatsSummary
    away_stats: TeamMatchStatsSummary
    player_stats: tuple[PlayerMatchStatsSummary, ...] = ()


class MatchStateResponse(BaseModel):
    """Complete authoritative state snapshot returned by match endpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str
    seed: int
    status: MatchStatus
    tick: int = Field(ge=0)
    sequence_number: int = Field(ge=0)
    speed: FiniteFloat = Field(default=1.0, gt=0.0)
    world: WorldState
    player_names: dict[str, str] = Field(default_factory=dict)
    statistics: MatchStatisticsResponse
    recent_events: tuple[MatchEvent, ...] = ()
    home_tactics: TeamInstruction
    away_tactics: TeamInstruction


class MatchStreamMessage(BaseModel):
    """Ordered WebSocket/stream message keyed by (match_id, tick, sequence_number)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str
    tick: int = Field(ge=0)
    sequence_number: int = Field(ge=0)
    status: MatchStatus
    world: WorldState
    new_events: tuple[MatchEvent, ...] = ()
    statistics: MatchStatisticsResponse
    is_snapshot: bool = False


class ExperimentStartRequest(BaseModel):
    """Request to queue or resolve a controlled experiment record (§17.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(default="suite_e1_to_e8", min_length=1)
    config_path: str = Field(default="experiments/configs/research_suite.yaml", min_length=1)
    use_saved_results: bool = True


class ExperimentStatusResponse(BaseModel):
    """Experiment execution/provenance metadata returned by GET /experiments/{id}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    status: str
    generated_at: str | None = None
    dataset_competition: str | None = None
    dataset_season: str | None = None
    highest_verified_claim_level: str | None = None
    report_path: str | None = None


class ExperimentResultsResponse(BaseModel):
    """Structured experiment outcomes returned by GET /experiments/{id}/results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    status: str
    results: dict[str, Any] = Field(default_factory=dict)
    report_markdown: str | None = None
