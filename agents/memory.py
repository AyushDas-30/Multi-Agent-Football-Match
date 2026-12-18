"""Structured, bounded per-agent memory state (Section 9.5)."""

from pydantic import BaseModel, ConfigDict, Field

from simulation.actions.schemas import ActionType
from simulation.ball_state import BallPossessionState
from simulation.coordinates import FiniteFloat, Position2D, Velocity2D
from simulation.player_state import PlayerRole


class EntitySighting(BaseModel):
    """Last known observation of an entity cached until memory expiry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str = Field(min_length=1)
    team_id: str | None = Field(default=None, min_length=1)
    role: PlayerRole | None = None
    position: Position2D
    velocity: Velocity2D
    seen_tick: int = Field(ge=0)
    ball_height: FiniteFloat = Field(default=0.0, ge=0.0)
    ball_possession_state: BallPossessionState | None = None
    ball_owner_id: str | None = None


class ActionOutcomeSummary(BaseModel):
    """Bounded record of a proposed action and its observed outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick: int = Field(ge=0)
    action_type: ActionType
    succeeded: bool = True
    reason: str | None = None


class AgentMemory(BaseModel):
    """Bounded structured memory retained by a single PlayerAgent across ticks."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    max_recent_actions: int = Field(default=8, ge=1, le=32)
    last_sightings: dict[str, EntitySighting] = Field(default_factory=dict)
    recent_actions: list[ActionOutcomeSummary] = Field(default_factory=list)
    current_assignment: str | None = None
    marking_target_id: str | None = None
    fatigue_level: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    last_decision_tick: int = -1

    def prune_expired_sightings(self, current_tick: int, expiry_ticks: int) -> None:
        """Remove cached sightings older than expiry_ticks."""
        expired = [
            key
            for key, sighting in self.last_sightings.items()
            if (current_tick - sighting.seen_tick) > expiry_ticks
        ]
        for key in expired:
            del self.last_sightings[key]

    def record_sighting(self, sighting: EntitySighting) -> None:
        """Store or refresh the latest sighting for an observed entity."""
        self.last_sightings[sighting.entity_id] = sighting

    def record_action(
        self, summary: ActionOutcomeSummary, fatigue_level: float
    ) -> None:
        """Append bounded action outcome history and update fatigue estimate."""
        self.recent_actions.append(summary)
        if len(self.recent_actions) > self.max_recent_actions:
            self.recent_actions = self.recent_actions[-self.max_recent_actions :]
        self.last_decision_tick = summary.tick
        self.fatigue_level = min(1.0, max(0.0, fatigue_level))
