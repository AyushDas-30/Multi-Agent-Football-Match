"""Common player-agent and policy interfaces (Section 9.1)."""

from abc import ABC, abstractmethod
from typing import Protocol

from agents.memory import ActionOutcomeSummary, AgentMemory
from agents.observations import AgentObservation
from simulation.actions.schemas import Action
from simulation.player_state import PlayerRole
from simulation.world_state import WorldState
from tactics.instructions import TeamInstruction


class ActionPolicy(Protocol):
    """Protocol implemented by all rule, utility, imitation, and RL policies."""

    def select_action(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> Action:
        """Choose an Action given filtered observation, tactical instruction, and memory."""


class BasePlayerAgent(ABC):
    """Abstract base class defining the common 22-agent interface."""

    player_id: str
    team_id: str
    role: PlayerRole
    memory: AgentMemory

    @abstractmethod
    def observe(self, world_state: WorldState) -> AgentObservation:
        """Return the agent's local observation from a consistent world snapshot."""

    @abstractmethod
    def decide(
        self, observation: AgentObservation, team_instruction: TeamInstruction
    ) -> Action:
        """Return a proposed action given observation and team instructions."""

    @abstractmethod
    def update_memory(
        self,
        observation: AgentObservation,
        action: Action,
        result: ActionOutcomeSummary,
    ) -> None:
        """Update bounded internal memory after action resolution."""
