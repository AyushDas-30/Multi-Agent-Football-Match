"""Typed match replay, reproducibility metadata, and verification schemas (§16.1)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from simulation.actions.schemas import Action
from simulation.config import SimulationConfig
from simulation.coordinates import FiniteFloat
from simulation.events.schemas import MatchEvent
from simulation.world_state import WorldState
from tactics.formations import FormationName
from tactics.instructions import TeamInstruction


class ReproducibilityMetadata(BaseModel):
    """Full run provenance required to reproduce and audit a match (§16.1, §24.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_id: str = Field(min_length=1)
    seed: int
    engine_version: str = Field(min_length=1)
    physics_config_version: str = Field(min_length=1)
    rule_config_version: str = Field(default="1.0.0", min_length=1)
    dt_seconds: FiniteFloat = Field(gt=0.0)
    home_team_id: str = Field(min_length=1)
    away_team_id: str = Field(min_length=1)
    home_team_name: str | None = None
    away_team_name: str | None = None
    home_formation: FormationName
    away_formation: FormationName
    home_lineup: tuple[str, ...]
    away_lineup: tuple[str, ...]
    player_profile_versions: dict[str, str] = Field(default_factory=dict)
    player_skills: dict[str, float] = Field(default_factory=dict)
    policy_versions: dict[str, str] = Field(default_factory=dict)
    tactical_controller_versions: dict[str, str] = Field(default_factory=dict)
    dataset_provenance: str = Field(default="synthetic_stage1_baseline", min_length=1)
    config: SimulationConfig


class StateHashRecord(BaseModel):
    """Periodic canonical SHA-256 hash of authoritative WorldState at a given tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick: int = Field(ge=0)
    state_hash: str = Field(min_length=64, max_length=64)


class ManualSubstitutionInput(BaseModel):
    """Accepted manual substitution recorded at the tick it takes effect (Backlog item 2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: str = Field(min_length=1)
    player_out_id: str = Field(min_length=1)
    player_in_id: str = Field(min_length=1)
    reason: str = Field(default="manual_tactical", min_length=1)


class RecordedTickInputs(BaseModel):
    """Tick-indexed decided player actions, active instructions, and external transitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick: int = Field(ge=0)
    actions: dict[str, Action] = Field(default_factory=dict)
    instructions: dict[str, TeamInstruction] = Field(default_factory=dict)
    substitutions: tuple[ManualSubstitutionInput, ...] = ()
    second_half_started: bool = False


class MatchReplay(BaseModel):
    """Serializable deterministic replay bundle for verifying or reviewing a match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ReproducibilityMetadata
    initial_world: WorldState
    tick_inputs: tuple[RecordedTickInputs, ...] = ()
    state_hashes: tuple[StateHashRecord, ...] = ()
    events: tuple[MatchEvent, ...] = ()
    pending_substitutions: tuple[ManualSubstitutionInput, ...] = ()
    final_world: WorldState


class ReplayVerificationResult(BaseModel):
    """Outcome of replaying recorded inputs through SimulationEngine (§16.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    matched: bool
    first_divergent_tick: int | None = Field(default=None, ge=0)
    divergence_reason: str | None = None
    verified_ticks: int = Field(ge=0)
