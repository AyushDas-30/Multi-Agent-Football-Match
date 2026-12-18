"""Decentralized CTDE actor execution policy & 22-agent factory (§11.4, §24.3)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from agents.memory import AgentMemory
from agents.observations import AgentObservation, ObservationConfig
from agents.player_agent import PlayerAgent, create_rl_agents
from agents.policies.rl_policy import RLSelectorFn
from agents.policies.utility import UtilityWeightsConfig
from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.profiles.schemas import PlayerProfile
from simulation.config import PhysicsConfig
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from tactics.instructions import TeamInstruction
from training.mappo.networks import MAPPOActorNet
from training.rollout.encoding import encode_multi_agent_observation


def make_mappo_selector(
    actor: MAPPOActorNet,
    pitch: Pitch,
    *,
    profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    include_behaviour: bool = True,
    pressure_radius_m: float = 4.5,
    stochastic: bool = False,
    seed: int | None = None,
) -> RLSelectorFn:
    """Create a decentralized RLSelectorFn backed solely by MAPPOActorNet (no critic)."""
    prof_map = profiles or {}
    beh_map = behaviour_profiles or {}
    rng = np.random.default_rng(seed) if stochastic else None
    cond_cache: dict[tuple[str, PlayerRole], object] = {}

    def _select(
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
        mask: np.ndarray,
    ) -> int:
        del memory
        key = (observation.player_id, observation.role)
        cond = cond_cache.get(key)
        if cond is None:
            cond = extract_conditioning_vector(
                prof_map.get(observation.player_id),
                role=observation.role,
                behaviour_profile=beh_map.get(observation.player_id),
                include_behaviour=include_behaviour,
            )
            cond_cache[key] = cond
        obs_vec = encode_multi_agent_observation(
            observation,
            cond,  # type: ignore[arg-type]
            team_instruction,
            pitch,
            pressure_radius_m=pressure_radius_m,
        )
        return actor.select_rl_action(obs_vec, mask, stochastic=stochastic, rng=rng)

    return _select


def create_mappo_agents(
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    actor: MAPPOActorNet,
    *,
    profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    weights: UtilityWeightsConfig | None = None,
    physics: PhysicsConfig | None = None,
    observation_config: ObservationConfig | None = None,
    include_behaviour: bool = True,
    pressure_radius_m: float = 4.5,
    stochastic: bool = False,
    seed: int | None = None,
) -> dict[str, PlayerAgent]:
    """Instantiate 22 decentralized MAPPO agents sharing one parameter-shared actor."""
    selector = make_mappo_selector(
        actor,
        pitch,
        profiles=profiles,
        behaviour_profiles=behaviour_profiles,
        include_behaviour=include_behaviour,
        pressure_radius_m=pressure_radius_m,
        stochastic=stochastic,
        seed=seed,
    )
    return create_rl_agents(
        players=players,
        pitch=pitch,
        profiles=profiles,
        behaviour_profiles=behaviour_profiles,
        weights=weights,
        physics=physics,
        observation_config=observation_config,
        selector=selector,
        include_behaviour=include_behaviour,
    )
