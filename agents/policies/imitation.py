"""Imitation-learning policy and utility prior integration for PlayerAgents (§11.3, §18)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from agents.memory import AgentMemory
from agents.observations import AgentObservation
from agents.policies.utility import (
    ScoredActionCandidate,
    UtilityPolicy,
    UtilityWeightsConfig,
)
from player_model.behaviour.schemas import (
    CoarseDecisionClass,
    PassDirectionBin,
    PlayerBehaviouralProfile,
)
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import Action, ActionType, PassAction
from simulation.config import PhysicsConfig
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPlayPhase
from tactics.instructions import TeamInstruction
from training.imitation.features import encode_observation_features
from training.imitation.model import (
    ActionImitationNet,
    ImitationPrediction,
    predict_from_features,
)
from training.imitation.storage import load_imitation_checkpoint

_ACTION_TO_IMITATION_CLASS: dict[ActionType, CoarseDecisionClass] = {
    ActionType.PASS: CoarseDecisionClass.PASS,
    ActionType.DRIBBLE: CoarseDecisionClass.DRIBBLE,
    ActionType.SHOOT: CoarseDecisionClass.SHOOT,
    ActionType.CLEAR: CoarseDecisionClass.CLEAR,
}


def _classify_candidate_pass_dir(action: PassAction, observation: AgentObservation) -> PassDirectionBin:
    dx = action.target_position.x - observation.own_position.x
    forward_dx = dx if observation.attacks_positive_x else -dx
    if forward_dx >= 3.0:
        return PassDirectionBin.FORWARD
    if forward_dx <= -3.0:
        return PassDirectionBin.BACKWARD
    return PassDirectionBin.SQUARE


def _score_candidate_with_imitation(
    candidate: ScoredActionCandidate,
    observation: AgentObservation,
    prediction: ImitationPrediction,
    prior_blend_weight: float,
) -> ScoredActionCandidate:
    cls_label = _ACTION_TO_IMITATION_CLASS.get(candidate.action.action_type)
    cls_prob = (
        prediction.action_probs.get(cls_label.value, 1e-4)
        if cls_label is not None
        else 1e-4
    )
    log_prior = math.log(max(1e-6, cls_prob))
    dir_log = 0.0
    if isinstance(candidate.action, PassAction):
        pass_dir = _classify_candidate_pass_dir(candidate.action, observation)
        dir_prob = prediction.pass_dir_probs.get(pass_dir.value, 1.0 / 3.0)
        dir_log = math.log(max(1e-3, dir_prob))

    if prior_blend_weight > 0.0:
        total = candidate.utility + prior_blend_weight * (log_prior + 0.15 * dir_log)
        factors = {
            "utility": candidate.utility,
            "imitation_log_prior": prior_blend_weight * log_prior,
            "pass_dir_prior": prior_blend_weight * 0.15 * dir_log,
        }
    else:
        total = log_prior + (0.25 * dir_log) + (0.05 * candidate.utility)
        factors = {
            "imitation_log_prob": log_prior,
            "pass_dir_log_prob": 0.25 * dir_log,
            "utility_tiebreak": 0.05 * candidate.utility,
        }
    return ScoredActionCandidate(action=candidate.action, utility=total, factors=factors)


class ImitationPolicy:
    """ActionPolicy using a trained ActionImitationNet directly or as a UtilityPolicy prior."""

    def __init__(
        self,
        pitch: Pitch,
        physics: PhysicsConfig,
        model: ActionImitationNet,
        *,
        profile: PlayerProfile | None = None,
        behaviour_profile: PlayerBehaviouralProfile | None = None,
        weights: UtilityWeightsConfig | None = None,
        slot_index: int | None = None,
        prior_blend_weight: float = 0.0,
        stochastic: bool = False,
        seed: int | None = None,
        pressure_radius_m: float = 4.5,
        include_behaviour: bool = True,
    ) -> None:
        if prior_blend_weight < 0.0:
            raise ValueError("prior_blend_weight must be non-negative.")
        self.pitch = pitch
        self.physics = physics
        self.model = model
        self.model.eval()
        self.prior_blend_weight = prior_blend_weight
        self.stochastic = stochastic
        self.pressure_radius_m = pressure_radius_m
        self._rng = np.random.default_rng(seed) if stochastic else None
        self._utility_policy = UtilityPolicy(
            pitch=pitch,
            physics=physics,
            profile=profile,
            weights=weights,
            slot_index=slot_index,
            behaviour_profile=behaviour_profile,
            include_behaviour=include_behaviour,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        pitch: Pitch,
        physics: PhysicsConfig,
        *,
        profile: PlayerProfile | None = None,
        behaviour_profile: PlayerBehaviouralProfile | None = None,
        weights: UtilityWeightsConfig | None = None,
        slot_index: int | None = None,
        prior_blend_weight: float = 0.0,
        stochastic: bool = False,
        seed: int | None = None,
    ) -> ImitationPolicy:
        """Instantiate an ImitationPolicy directly from a saved checkpoint directory."""
        loaded = load_imitation_checkpoint(checkpoint_dir)
        return cls(
            pitch=pitch,
            physics=physics,
            model=loaded.model,
            profile=profile,
            behaviour_profile=behaviour_profile,
            weights=weights,
            slot_index=slot_index,
            prior_blend_weight=prior_blend_weight,
            stochastic=stochastic,
            seed=seed,
            pressure_radius_m=loaded.metadata.config.pressure_radius_m,
            include_behaviour=loaded.metadata.config.include_behaviour_conditioning,
        )

    def predict(self, observation: AgentObservation) -> ImitationPrediction:
        """Return predicted on-ball action, pass-direction, and risk probability maps."""
        cond = self._utility_policy.conditioning_for(observation.role)
        feat = encode_observation_features(
            observation,
            cond,
            self.pitch,
            pressure_radius_m=self.pressure_radius_m,
        )
        return predict_from_features(self.model, feat)

    def _score_with_prediction(
        self,
        base_candidates: tuple[ScoredActionCandidate, ...],
        observation: AgentObservation,
        prediction: ImitationPrediction,
    ) -> tuple[ScoredActionCandidate, ...]:
        return tuple(
            _score_candidate_with_imitation(
                candidate, observation, prediction, self.prior_blend_weight
            )
            for candidate in base_candidates
        )

    def score_candidates(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> tuple[ScoredActionCandidate, ...]:
        """Score legal candidates via imitation probabilities (or blended utility + prior)."""
        base_candidates = self._utility_policy.score_candidates(
            observation, team_instruction, memory
        )
        if (
            observation.role == PlayerRole.GK
            or observation.play_phase != MatchPlayPhase.LIVE
            or not observation.has_ball
        ):
            return base_candidates
        return self._score_with_prediction(base_candidates, observation, self.predict(observation))

    def _sample_action_by_class(
        self,
        prediction: ImitationPrediction,
        scored: tuple[ScoredActionCandidate, ...],
    ) -> Action:
        assert self._rng is not None
        available_classes: list[tuple[ActionType, float]] = []
        seen: set[ActionType] = set()
        for cand in scored:
            act_type = cand.action.action_type
            cls_label = _ACTION_TO_IMITATION_CLASS.get(act_type)
            if cls_label is None or act_type in seen:
                continue
            seen.add(act_type)
            if self.prior_blend_weight > 0.0:
                best_u = max(c.utility for c in scored if c.action.action_type == act_type)
                available_classes.append((act_type, best_u))
            else:
                available_classes.append(
                    (act_type, max(1e-6, prediction.action_probs.get(cls_label.value, 1e-6)))
                )
        if not available_classes:
            return max(scored, key=lambda item: item.utility).action
        raw_weights = np.asarray([weight for _, weight in available_classes], dtype=np.float64)
        if self.prior_blend_weight > 0.0:
            shifted = raw_weights - np.max(raw_weights)
            probs = np.exp(shifted)
            probs /= probs.sum()
        else:
            probs = raw_weights / raw_weights.sum()
        chosen_idx = int(self._rng.choice(len(available_classes), p=probs))
        chosen_type = available_classes[chosen_idx][0]
        class_candidates = [c for c in scored if c.action.action_type == chosen_type]
        return max(class_candidates, key=lambda item: item.utility).action

    def select_action(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> Action:
        """Select highest-scoring (or seeded sampled) legal Action."""
        base_candidates = self._utility_policy.score_candidates(
            observation, team_instruction, memory
        )
        if (
            observation.role == PlayerRole.GK
            or observation.play_phase != MatchPlayPhase.LIVE
            or not observation.has_ball
        ):
            return max(base_candidates, key=lambda item: item.utility).action
        prediction = self.predict(observation)
        scored = self._score_with_prediction(base_candidates, observation, prediction)
        if self.stochastic and self._rng is not None:
            return self._sample_action_by_class(prediction, scored)
        return max(scored, key=lambda item: item.utility).action
