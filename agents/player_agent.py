"""Concrete PlayerAgent implementation and 22-agent factory (Section 9)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from agents.base import ActionPolicy, BasePlayerAgent
from agents.memory import ActionOutcomeSummary, AgentMemory
from agents.observations import (
    AgentObservation,
    ObservationConfig,
    TickSightingCache,
    build_agent_observation,
    update_sightings_only,
)
from agents.policies.rl_policy import RLPolicy, RLSelectorFn
from agents.policies.rule_based import RuleBasedPolicy
from agents.policies.utility import UtilityPolicy, UtilityWeightsConfig
from player_model.behaviour.schemas import PlayerBehaviouralProfile

if TYPE_CHECKING:
    from agents.policies.imitation import ImitationPolicy
    from training.imitation.model import ActionImitationNet
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import Action
from simulation.config import PhysicsConfig
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import WorldState
from tactics.instructions import TeamInstruction


class PlayerAgent(BasePlayerAgent):
    """Stateful player agent conditioned on identity, role, policy, and bounded memory."""

    def __init__(
        self,
        player_id: str,
        team_id: str,
        role: PlayerRole,
        policy: ActionPolicy,
        pitch: Pitch,
        observation_config: ObservationConfig | None = None,
        profile: PlayerProfile | dict[str, str | float] | None = None,
    ) -> None:
        self.player_id = player_id
        self.team_id = team_id
        self.role = role
        self.policy = policy
        self.pitch = pitch
        self.observation_config = observation_config or ObservationConfig()
        self.profile = profile
        self.memory = AgentMemory()

    def observe(
        self,
        world_state: WorldState,
        recent_events: tuple[MatchEvent, ...] = (),
        *,
        sighting_cache: TickSightingCache | None = None,
        compute_passing_lanes: bool = True,
    ) -> AgentObservation:
        """Build a sight-filtered local observation from world_state."""
        player = (
            sighting_cache.player_by_id.get(self.player_id)
            if sighting_cache is not None
            else world_state.get_player(self.player_id)
        )
        if player is None:
            raise KeyError(f"Player {self.player_id!r} missing from WorldState.")
        return build_agent_observation(
            observer=player,
            world=world_state,
            memory=self.memory,
            pitch=self.pitch,
            config=self.observation_config,
            recent_events=recent_events,
            sighting_cache=sighting_cache,
            compute_passing_lanes=compute_passing_lanes,
        )

    def refresh_sightings(self, player: PlayerState, sighting_cache: TickSightingCache) -> None:
        """Update bounded sighting memory on non-decision ticks without allocating an observation."""
        update_sightings_only(player, sighting_cache, self.memory, self.observation_config)

    def decide(
        self, observation: AgentObservation, team_instruction: TeamInstruction
    ) -> Action:
        """Propose an action using the agent's policy, observation, and instructions."""
        return self.policy.select_action(observation, team_instruction, self.memory)

    def update_memory(
        self,
        observation: AgentObservation,
        action: Action,
        result: ActionOutcomeSummary,
    ) -> None:
        """Record bounded action outcome and current fatigue level."""
        fatigue = 1.0 - (observation.stamina / 100.0)
        self.memory.record_action(result, fatigue)


def _build_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    policy_factory: Callable[[PlayerState, int], ActionPolicy],
    observation_config: ObservationConfig | None = None,
    profiles: Mapping[str, PlayerProfile] | None = None,
) -> dict[str, PlayerAgent]:
    active_obs_cfg = observation_config or ObservationConfig()
    team_slot_counters: dict[str, int] = {}
    agents: dict[str, PlayerAgent] = {}
    for player in sorted(players, key=lambda p: (p.team_id, p.player_id)):
        slot_index = team_slot_counters.get(player.team_id, 0)
        team_slot_counters[player.team_id] = slot_index + 1
        profile = profiles.get(player.player_id) if profiles is not None else None
        agents[player.player_id] = PlayerAgent(
            player_id=player.player_id,
            team_id=player.team_id,
            role=player.role,
            policy=policy_factory(player, slot_index),
            pitch=pitch,
            observation_config=active_obs_cfg,
            profile=profile,
        )
    return agents


def create_baseline_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    physics: PhysicsConfig | None = None,
    observation_config: ObservationConfig | None = None,
) -> dict[str, PlayerAgent]:
    """Instantiate 22 baseline PlayerAgent instances keyed by player_id."""
    active_physics = physics or PhysicsConfig()
    return _build_agents(
        players=players,
        pitch=pitch,
        observation_config=observation_config,
        policy_factory=lambda _player, slot: RuleBasedPolicy(
            pitch=pitch, physics=active_physics, slot_index=slot
        ),
    )


def create_utility_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    profiles: Mapping[str, PlayerProfile] | None = None,
    weights: UtilityWeightsConfig | None = None,
    physics: PhysicsConfig | None = None,
    observation_config: ObservationConfig | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    include_behaviour: bool = True,
) -> dict[str, PlayerAgent]:
    """Instantiate 22 player-conditioned UtilityPolicy agents keyed by player_id."""
    active_physics = physics or PhysicsConfig()
    active_weights = weights or UtilityWeightsConfig()
    return _build_agents(
        players=players,
        pitch=pitch,
        observation_config=observation_config,
        profiles=profiles,
        policy_factory=lambda player, slot: UtilityPolicy(
            pitch=pitch,
            physics=active_physics,
            profile=profiles.get(player.player_id) if profiles is not None else None,
            weights=active_weights,
            slot_index=slot,
            behaviour_profile=(
                behaviour_profiles.get(player.player_id)
                if behaviour_profiles is not None
                else None
            ),
            include_behaviour=include_behaviour,
        ),
    )


def create_imitation_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    model: ActionImitationNet,
    *,
    profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    weights: UtilityWeightsConfig | None = None,
    physics: PhysicsConfig | None = None,
    observation_config: ObservationConfig | None = None,
    prior_blend_weight: float = 0.0,
    stochastic: bool = False,
    seed: int | None = None,
    include_behaviour: bool = True,
) -> dict[str, PlayerAgent]:
    """Instantiate 22 ImitationPolicy agents sharing one player-conditioned network."""
    from agents.policies.imitation import ImitationPolicy

    active_physics = physics or PhysicsConfig()
    active_weights = weights or UtilityWeightsConfig()
    return _build_agents(
        players=players,
        pitch=pitch,
        observation_config=observation_config,
        profiles=profiles,
        policy_factory=lambda player, slot: ImitationPolicy(
            pitch=pitch,
            physics=active_physics,
            model=model,
            profile=profiles.get(player.player_id) if profiles is not None else None,
            behaviour_profile=(
                behaviour_profiles.get(player.player_id)
                if behaviour_profiles is not None
                else None
            ),
            weights=active_weights,
            slot_index=slot,
            prior_blend_weight=prior_blend_weight,
            stochastic=stochastic,
            seed=(seed + slot if seed is not None else None),
            include_behaviour=include_behaviour,
        ),
    )


def create_rl_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    *,
    profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    weights: UtilityWeightsConfig | None = None,
    physics: PhysicsConfig | None = None,
    observation_config: ObservationConfig | None = None,
    selector: RLSelectorFn | None = None,
    include_behaviour: bool = True,
) -> dict[str, PlayerAgent]:
    """Instantiate 22 RLPolicy agents supporting queued env steps or a selector callback."""
    active_physics = physics or PhysicsConfig()
    active_weights = weights or UtilityWeightsConfig()
    return _build_agents(
        players=players,
        pitch=pitch,
        observation_config=observation_config,
        profiles=profiles,
        policy_factory=lambda player, slot: RLPolicy(
            pitch=pitch,
            physics=active_physics,
            profile=profiles.get(player.player_id) if profiles is not None else None,
            behaviour_profile=(
                behaviour_profiles.get(player.player_id)
                if behaviour_profiles is not None
                else None
            ),
            weights=active_weights,
            slot_index=slot,
            selector=selector,
            include_behaviour=include_behaviour,
        ),
    )
