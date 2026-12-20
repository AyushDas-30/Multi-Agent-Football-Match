"""Authoritative PettingZoo-compatible multi-agent football environment wrapper (§5, §11.4, §19)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np

from agents.observations import AgentObservation, ObservationConfig
from agents.player_agent import PlayerAgent
from agents.policies.imitation import ImitationPolicy
from agents.policies.rl_policy import NUM_RL_ACTIONS, RLActionChoice, RLPolicy
from agents.policies.rule_based import RuleBasedPolicy
from agents.policies.utility import UtilityPolicy, UtilityWeightsConfig
from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import Action
from simulation.config import SimulationConfig, make_simulation_config_for_version
from simulation.engine import SimulationEngine
from simulation.events.schemas import MatchEvent
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.replay.period_transition import (
    pick_kickoff_taker,
    place_kickoff_taker_at_center,
    prepare_second_half_world,
)
from simulation.world_state import MatchPeriod, MatchPlayPhase, WorldState, create_kickoff_world_state
from tactics.controller import BasicTacticalController, create_team_controllers
from tactics.formations import create_twenty_two_players
from tactics.instructions import TeamInstruction
from training.imitation.features import (
    ON_BALL_ACTION_CLASSES,
    encode_observation_features,
)
from training.imitation.model import ActionImitationNet, predict_from_features
from training.rewards.calculator import RewardCalculator, compute_behaviour_kl_penalty
from training.rewards.schemas import RewardComponentBreakdown
from training.rollout.encoding import (
    AGENT_OBS_DIM,
    GLOBAL_STATE_DIM,
    encode_global_state,
    encode_multi_agent_observation,
)
from training.rollout.schemas import (
    BoxSpaceSpec,
    ControlledTeamsMode,
    DiscreteSpaceSpec,
    MultiAgentEnvConfig,
    OpponentPolicyMode,
)

_CHOICE_TO_IMITATION_IDX: dict[RLActionChoice, int] = {
    RLActionChoice.PASS_FORWARD: 0,
    RLActionChoice.PASS_SAFE: 0,
    RLActionChoice.DRIBBLE_FORWARD: 1,
    RLActionChoice.DRIBBLE_SAFE: 1,
    RLActionChoice.SHOOT_GOAL: 2,
    RLActionChoice.CLEAR_BALL: 3,
}


def _select_controlled_ids(
    players: tuple[PlayerState, ...],
    home_team_id: str,
    away_team_id: str,
    config: MultiAgentEnvConfig,
) -> list[str]:
    ordered = sorted(
        players,
        key=lambda p: (0 if p.team_id == home_team_id else 1, p.player_id),
    )
    allowed_teams = {
        ControlledTeamsMode.BOTH: {home_team_id, away_team_id},
        ControlledTeamsMode.HOME: {home_team_id},
        ControlledTeamsMode.AWAY: {away_team_id},
    }[config.controlled_teams]
    return [
        p.player_id
        for p in ordered
        if p.team_id in allowed_teams
        and (config.control_goalkeepers or p.role != PlayerRole.GK)
    ]


class FootballMultiAgentEnv:
    """Simultaneous PettingZoo-compatible multi-agent API wrapping SimulationEngine."""

    metadata: dict[str, Any] = {
        "render_modes": [],
        "name": "football_multi_agent_v0",
        "is_parallelizable": True,
    }

    def __init__(
        self,
        config: MultiAgentEnvConfig | None = None,
        *,
        sim_config: SimulationConfig | None = None,
        observation_config: ObservationConfig | None = None,
        stat_profiles: Mapping[str, PlayerProfile] | None = None,
        behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
        utility_weights: UtilityWeightsConfig | None = None,
        imitation_model: ActionImitationNet | None = None,
        home_team_id: str = "home",
        away_team_id: str = "away",
    ) -> None:
        self.config = config or MultiAgentEnvConfig()
        base_sim = sim_config or make_simulation_config_for_version(
            self.config.physics_config_version, seed=self.config.seed
        )
        self.sim_config = base_sim.model_copy(
            update={
                "seed": self.config.seed,
                "timing": base_sim.timing.model_copy(
                    update={"half_duration_seconds": self.config.nominal_half_seconds}
                ),
            }
        )
        self.obs_config = observation_config or ObservationConfig()
        self.pitch = Pitch(config=self.sim_config.pitch)
        self.stat_profiles = dict(stat_profiles) if stat_profiles else {}
        self.behaviour_profiles = dict(behaviour_profiles) if behaviour_profiles else {}
        self.utility_weights = utility_weights or UtilityWeightsConfig()
        self.imitation_model = imitation_model
        if self.imitation_model is not None:
            self.imitation_model.eval()
        self.home_team_id = home_team_id
        self.away_team_id = away_team_id

        template_players = create_twenty_two_players(
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            pitch=self.pitch,
            home_formation=self.config.home_formation,
            away_formation=self.config.away_formation,
        )
        self.possible_agents: list[str] = _select_controlled_ids(
            template_players, home_team_id, away_team_id, self.config
        )
        self.agents: list[str] = []
        self._obs_space = BoxSpaceSpec(shape=(AGENT_OBS_DIM,), low=-1.0, high=1.0)
        self._act_space = DiscreteSpaceSpec(n=NUM_RL_ACTIONS)
        self.state_space = BoxSpaceSpec(shape=(GLOBAL_STATE_DIM,), low=-1.0, high=1.0)
        self.observation_spaces: dict[str, BoxSpaceSpec] = {
            aid: self._obs_space for aid in self.possible_agents
        }
        self.action_spaces: dict[str, DiscreteSpaceSpec] = {
            aid: self._act_space for aid in self.possible_agents
        }

        self.reward_calculator = RewardCalculator(config=self.config.reward_weights, pitch=self.pitch)
        self._engine: SimulationEngine | None = None
        self._agents_map: dict[str, PlayerAgent] = {}
        self._controllers: dict[str, BasicTacticalController] = {}
        self._instructions: dict[str, TeamInstruction] = {}
        self._last_raw_obs: dict[str, AgentObservation] = {}
        self._last_masks: dict[str, np.ndarray] = {}
        self._ticks_elapsed: int = 0
        self._episode_step: int = 0

    def observation_space(self, agent: str) -> BoxSpaceSpec:
        """Return per-agent observation space spec."""
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> DiscreteSpaceSpec:
        """Return per-agent discrete action space spec."""
        return self.action_spaces[agent]

    @property
    def world(self) -> WorldState:
        """Read-only accessor to current authoritative WorldState."""
        if self._engine is None:
            raise RuntimeError("Environment must be reset() before accessing world.")
        return self._engine.world

    def _build_all_agents(self, players: tuple[PlayerState, ...]) -> dict[str, PlayerAgent]:
        controlled_set = set(self.possible_agents)
        slot_counts: dict[str, int] = {}
        built: dict[str, PlayerAgent] = {}
        for p in sorted(players, key=lambda item: (item.team_id, item.player_id)):
            slot = slot_counts.get(p.team_id, 0)
            slot_counts[p.team_id] = slot + 1
            prof = self.stat_profiles.get(p.player_id)
            beh = self.behaviour_profiles.get(p.player_id)
            if p.player_id in controlled_set:
                policy: Any = RLPolicy(
                    pitch=self.pitch,
                    physics=self.sim_config.physics,
                    profile=prof,
                    behaviour_profile=beh,
                    weights=self.utility_weights,
                    slot_index=slot,
                    include_behaviour=self.config.include_behaviour,
                )
            else:
                policy = self._build_opponent_policy(slot, prof, beh)
            built[p.player_id] = PlayerAgent(
                player_id=p.player_id,
                team_id=p.team_id,
                role=p.role,
                policy=policy,
                pitch=self.pitch,
                observation_config=self.obs_config,
                profile=prof,
            )
        return built

    def _build_opponent_policy(
        self,
        slot: int,
        profile: PlayerProfile | None,
        behaviour: PlayerBehaviouralProfile | None,
    ) -> Any:
        mode = self.config.opponent_policy
        if mode == OpponentPolicyMode.IMITATION and self.imitation_model is not None:
            return ImitationPolicy(
                pitch=self.pitch,
                physics=self.sim_config.physics,
                model=self.imitation_model,
                profile=profile,
                behaviour_profile=behaviour,
                weights=self.utility_weights,
                slot_index=slot,
                include_behaviour=self.config.include_behaviour,
            )
        if mode == OpponentPolicyMode.RULE_BASED:
            return RuleBasedPolicy(
                pitch=self.pitch, physics=self.sim_config.physics, slot_index=slot
            )
        return UtilityPolicy(
            pitch=self.pitch,
            physics=self.sim_config.physics,
            profile=profile,
            behaviour_profile=behaviour,
            weights=self.utility_weights,
            slot_index=slot,
            include_behaviour=self.config.include_behaviour,
        )

    def _current_instructions(self, world: WorldState) -> dict[str, TeamInstruction]:
        if not self._controllers:
            return {
                self.home_team_id: TeamInstruction(formation=self.config.home_formation),
                self.away_team_id: TeamInstruction(formation=self.config.away_formation),
            }
        return {
            tid: ctrl.review_if_due(world)
            for tid, ctrl in sorted(self._controllers.items())
        }

    def _capture_observations_and_masks(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        assert self._engine is not None
        world = self._engine.world
        self._instructions = self._engine.active_instructions
        if not self._instructions.get(self.home_team_id, TeamInstruction()).role_assignments:
            self._instructions = self._current_instructions(world)

        encoded: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        raw_obs: dict[str, AgentObservation] = {}
        for aid in self.possible_agents:
            agent = self._agents_map[aid]
            player = world.get_player(aid)
            if player is None or player.availability != PlayerAvailability.AVAILABLE:
                continue
            obs = agent.observe(world)
            raw_obs[aid] = obs
            instr = self._instructions[agent.team_id]
            rl_pol = agent.policy
            assert isinstance(rl_pol, RLPolicy)
            cond = rl_pol.utility_policy.conditioning_for(obs.role)
            encoded[aid] = encode_multi_agent_observation(
                obs,
                cond,
                instr,
                self.pitch,
                pressure_radius_m=self.config.pressure_radius_m,
            )
            masks[aid] = rl_pol.legal_action_mask(obs, instr, agent.memory)

        self._last_raw_obs = raw_obs
        self._last_masks = masks
        return encoded, masks

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Reset episode deterministically and return (observations, infos)."""
        del options
        if seed is not None:
            self.sim_config = self.sim_config.model_copy(update={"seed": int(seed)})
        players = create_twenty_two_players(
            home_team_id=self.home_team_id,
            away_team_id=self.away_team_id,
            pitch=self.pitch,
            home_formation=self.config.home_formation,
            away_formation=self.config.away_formation,
        )
        taker = pick_kickoff_taker(players, self.home_team_id, self.pitch)
        placed_players = place_kickoff_taker_at_center(players, taker.player_id, self.pitch)
        world = create_kickoff_world_state(
            match_id=f"marl_{self.sim_config.seed}",
            home_team_id=self.home_team_id,
            away_team_id=self.away_team_id,
            players=placed_players,
            pitch=self.pitch,
            taker_id=taker.player_id,
            nominal_half_seconds=self.config.nominal_half_seconds,
            stoppage_time_seconds=0.0,
        )
        home_profs = {
            pid: prof for pid, prof in self.stat_profiles.items() if pid.startswith(self.home_team_id)
        } or None
        away_profs = {
            pid: prof for pid, prof in self.stat_profiles.items() if pid.startswith(self.away_team_id)
        } or None
        self._controllers = (
            create_team_controllers(
                home_team_id=self.home_team_id,
                away_team_id=self.away_team_id,
                config=self.sim_config,
                pitch=self.pitch,
                home_instruction=TeamInstruction(formation=self.config.home_formation),
                away_instruction=TeamInstruction(formation=self.config.away_formation),
                home_profiles=home_profs,
                away_profiles=away_profs,
            )
            if self.config.use_tactical_controllers
            else {}
        )
        self._agents_map = self._build_all_agents(players)
        self._engine = SimulationEngine(
            initial_world=world,
            agents=self._agents_map,
            config=self.sim_config,
            pitch=self.pitch,
            controllers=self._controllers or None,
            team_instructions={
                self.home_team_id: TeamInstruction(formation=self.config.home_formation),
                self.away_team_id: TeamInstruction(formation=self.config.away_formation),
            },
        )
        self.reward_calculator.reset([p.player_id for p in players])
        self.agents = list(self.possible_agents)
        self._ticks_elapsed = 0
        self._episode_step = 0

        obs_vecs, masks = self._capture_observations_and_masks()
        infos = {
            aid: {
                "action_mask": masks[aid],
                "tick": world.tick,
                "match_time_seconds": world.simulation_time_seconds,
                "period": world.clock.period.value,
                "score": (world.home_score, world.away_score),
            }
            for aid in self.agents
            if aid in obs_vecs
        }
        return obs_vecs, infos

    def state(self) -> np.ndarray:
        """Return centralized CTDE global state vector of shape (GLOBAL_STATE_DIM,)."""
        if self._engine is None:
            raise RuntimeError("Environment must be reset() before calling state().")
        return encode_global_state(self._engine.world, self._instructions, self.pitch)

    def action_masks(self) -> dict[str, np.ndarray]:
        """Return cached per-agent boolean legal action masks for the current step."""
        return {aid: self._last_masks[aid].copy() for aid in self.agents if aid in self._last_masks}

    def agent_observation(self, agent: str) -> AgentObservation:
        """Return structured local AgentObservation for inspection or diagnostics."""
        return self._last_raw_obs[agent]

    def last_reward_totals(self) -> dict[str, RewardComponentBreakdown]:
        """Return cumulative episode component-wise reward totals per agent."""
        return {
            aid: self.reward_calculator.episode_totals.get(aid, RewardComponentBreakdown())
            for aid in self.possible_agents
        }

    def _compute_step_behaviour_kl(
        self,
        actions: Mapping[str, int | RLActionChoice | Action],
    ) -> dict[str, float]:
        cfg = self.config.reward_weights
        if self.imitation_model is None or cfg.behaviour_kl_coef <= 0.0:
            return {}
        kl_scores: dict[str, float] = {}
        on_ball_indices = (
            RLActionChoice.PASS_FORWARD,
            RLActionChoice.PASS_SAFE,
            RLActionChoice.DRIBBLE_FORWARD,
            RLActionChoice.DRIBBLE_SAFE,
            RLActionChoice.SHOOT_GOAL,
            RLActionChoice.CLEAR_BALL,
        )
        for aid, act in actions.items():
            obs = self._last_raw_obs.get(aid)
            if (
                obs is None
                or not obs.has_ball
                or isinstance(act, bool)
                or not isinstance(act, (int, RLActionChoice, np.integer))
            ):
                continue
            try:
                choice = RLActionChoice(int(act))
            except ValueError:
                continue
            if choice not in _CHOICE_TO_IMITATION_IDX:
                continue
            agent = self._agents_map[aid]
            rl_pol = agent.policy
            assert isinstance(rl_pol, RLPolicy)
            cond = rl_pol.utility_policy.conditioning_for(obs.role)
            feat = encode_observation_features(
                obs, cond, self.pitch, pressure_radius_m=self.config.pressure_radius_m
            )
            pred = predict_from_features(self.imitation_model, feat)
            mask = self._last_masks.get(aid)
            sub_mask = (
                np.asarray([bool(mask[int(c)]) for c in on_ball_indices], dtype=bool)
                if mask is not None
                else np.ones(len(on_ball_indices), dtype=bool)
            )
            ref_probs = np.asarray(
                [
                    pred.action_probs.get(ON_BALL_ACTION_CLASSES[_CHOICE_TO_IMITATION_IDX[c]].value, 1e-4)
                    for c in on_ball_indices
                ],
                dtype=np.float64,
            )
            agent_probs = np.asarray(
                [1.0 if c == choice else 0.0 for c in on_ball_indices], dtype=np.float64
            )
            kl_scores[aid] = compute_behaviour_kl_penalty(
                agent_probs,
                ref_probs,
                sub_mask,
                smoothing=cfg.behaviour_kl_smoothing,
            )
        return kl_scores

    def _queue_actions(
        self, actions: Mapping[str, int | RLActionChoice | Action]
    ) -> None:
        for aid in self.agents:
            pol = self._agents_map[aid].policy
            assert isinstance(pol, RLPolicy)
            pol.set_pending_action(actions.get(aid))

    def _clear_queued_actions(self) -> None:
        for aid in self.possible_agents:
            pol = self._agents_map[aid].policy
            if isinstance(pol, RLPolicy):
                pol.set_pending_action(None)

    def _advance_if_half_time(self) -> tuple[MatchEvent, ...]:
        assert self._engine is not None
        if self._engine.world.clock.period != MatchPeriod.HALF_TIME:
            return ()
        transition = prepare_second_half_world(
            world=self._engine.world,
            pitch=self.pitch,
            home_formation=self.config.home_formation,
            away_formation=self.config.away_formation,
            stoppage_time_seconds=0.0,
        )
        self._engine.apply_external_world_update(transition.world)
        return transition.events

    def step(
        self,
        actions: Mapping[str, int | RLActionChoice | Action],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Execute one multi-agent step cleanly inside authoritative SimulationEngine."""
        if not self.agents:
            return {}, {}, {}, {}, {}
        assert self._engine is not None
        active_ids = list(self.agents)
        all_player_ids = [p.player_id for p in self._engine.world.players]
        step_rewards: dict[str, float] = {aid: 0.0 for aid in active_ids}
        step_breakdowns: dict[str, RewardComponentBreakdown] = {
            aid: RewardComponentBreakdown() for aid in active_ids
        }
        kl_scores = self._compute_step_behaviour_kl(actions)
        dt = self.sim_config.timing.dt_seconds
        ticks_ran = 0
        fallback_flags: dict[str, bool] = {aid: False for aid in active_ids}
        all_events: list[MatchEvent] = []

        for sub_idx in range(self.config.action_repeat_ticks):
            if self._engine.world.play_phase == MatchPlayPhase.FULL_TIME:
                break
            if self._ticks_elapsed >= self.config.max_ticks:
                break
            half_events = self._advance_if_half_time()
            all_events.extend(half_events)
            self._queue_actions(actions)
            world_before = self._engine.world
            res = self._engine.step()
            self._ticks_elapsed += 1
            ticks_ran += 1
            events = half_events + res.events
            all_events.extend(res.events)

            for aid in active_ids:
                pol = self._agents_map[aid].policy
                if isinstance(pol, RLPolicy) and pol.last_used_fallback:
                    fallback_flags[aid] = True

            step_res = self.reward_calculator.evaluate_tick(
                world_before=world_before,
                world_after=res.world,
                events=events,
                contacts=res.contacts,
                instructions=self._engine.active_instructions,
                proposed_actions=res.proposed_actions,
                elapsed_seconds=dt,
                agent_ids=all_player_ids,
                behaviour_kl_by_agent=kl_scores if sub_idx == 0 else None,
            )
            for aid in active_ids:
                step_rewards[aid] += step_res.rewards.get(aid, 0.0)
                step_breakdowns[aid] = step_breakdowns[aid].merged(
                    step_res.breakdowns.get(aid, RewardComponentBreakdown())
                )

        self._clear_queued_actions()
        self._episode_step += 1

        terminated = self._engine.world.play_phase == MatchPlayPhase.FULL_TIME
        truncated = (not terminated) and (self._ticks_elapsed >= self.config.max_ticks)
        obs_vecs, masks = self._capture_observations_and_masks()
        terminations = {aid: terminated for aid in active_ids}
        truncations = {aid: truncated for aid in active_ids}
        infos = {
            aid: {
                "action_mask": masks.get(aid, np.ones(NUM_RL_ACTIONS, dtype=bool)),
                "used_fallback": fallback_flags[aid],
                "reward_breakdown": step_breakdowns[aid].model_dump(),
                "episode_reward_breakdown": self.reward_calculator.episode_totals[aid].model_dump(),
                "ticks_ran": ticks_ran,
                "tick": self._engine.world.tick,
                "match_time_seconds": self._engine.world.simulation_time_seconds,
                "period": self._engine.world.clock.period.value,
                "score": (self._engine.world.home_score, self._engine.world.away_score),
                "event_count": len(all_events),
            }
            for aid in active_ids
        }
        if terminated or truncated:
            self.agents = []
        return obs_vecs, step_rewards, terminations, truncations, infos

    def render(self) -> None:
        """No-op headless render hook complying with ParallelEnv API."""
        return None

    def close(self) -> None:
        """Release environment state references cleanly."""
        self.agents = []

    def to_pettingzoo_parallel_env(self) -> Any:
        """Wrap this environment as a native PettingZoo ParallelEnv when [rl] extras are installed."""
        from pettingzoo.utils.env import ParallelEnv  # type: ignore[import-not-found]

        outer = self

        class _PettingZooWrapper(ParallelEnv):  # type: ignore[misc]
            metadata = outer.metadata

            def __init__(self) -> None:
                self.possible_agents = list(outer.possible_agents)
                self.agents = list(outer.agents)
                self.observation_spaces = {
                    aid: outer.observation_space(aid).to_gymnasium_space()
                    for aid in self.possible_agents
                }
                self.action_spaces = {
                    aid: outer.action_space(aid).to_gymnasium_space()
                    for aid in self.possible_agents
                }

            def observation_space(self, agent: str) -> Any:
                return self.observation_spaces[agent]

            def action_space(self, agent: str) -> Any:
                return self.action_spaces[agent]

            def state(self) -> np.ndarray:
                return outer.state()

            def reset(
                self, seed: int | None = None, options: dict[str, Any] | None = None
            ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
                obs, infos = outer.reset(seed=seed, options=options)
                self.agents = list(outer.agents)
                return obs, infos

            def step(
                self, actions: Mapping[str, int]
            ) -> tuple[
                dict[str, np.ndarray],
                dict[str, float],
                dict[str, bool],
                dict[str, bool],
                dict[str, dict[str, Any]],
            ]:
                result = outer.step(actions)
                self.agents = list(outer.agents)
                return result

            def render(self) -> None:
                outer.render()

            def close(self) -> None:
                outer.close()
                self.agents = []

        return _PettingZooWrapper()


def extract_conditioning_for_players(
    players: tuple[PlayerState, ...],
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    behaviour_profiles: Mapping[str, PlayerBehaviouralProfile] | None = None,
    *,
    include_behaviour: bool = True,
) -> dict[str, Any]:
    """Resolve PlayerConditioningVector for all players via Step 15–16 extractor."""
    stats = stat_profiles or {}
    beh = behaviour_profiles or {}
    return {
        p.player_id: extract_conditioning_vector(
            stats.get(p.player_id),
            role=p.role,
            behaviour_profile=beh.get(p.player_id),
            include_behaviour=include_behaviour,
        )
        for p in players
    }
