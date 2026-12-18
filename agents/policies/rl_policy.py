"""Multi-agent discrete action space, legality masking, decoder, and RLPolicy (§5, §11.4, §18)."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
import math

import numpy as np

from agents.memory import AgentMemory
from agents.observations import AgentObservation
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from agents.policies.rule_based import move_toward, resolve_player_anchor
from agents.policies.utility import (
    ScoredActionCandidate,
    UtilityPolicy,
    UtilityWeightsConfig,
)
from player_model.behaviour.schemas import PlayerBehaviouralProfile
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import (
    Action,
    ClearAction,
    DribbleAction,
    HoldAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PressAction,
    ShootAction,
    TackleAction,
)
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, attacking_frame_to_world, world_to_attacking_frame
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPlayPhase
from tactics.instructions import TeamInstruction


class RLActionChoice(IntEnum):
    """Canonical discrete tactical meta-actions for Step 19–20 multi-agent policies."""

    HOLD_OR_ANCHOR = 0
    PASS_FORWARD = 1
    PASS_SAFE = 2
    DRIBBLE_FORWARD = 3
    DRIBBLE_SAFE = 4
    SHOOT_GOAL = 5
    CLEAR_BALL = 6
    PRESS_CARRIER = 7
    TACKLE_CARRIER = 8
    INTERCEPT_BALL = 9
    MOVE_SUPPORT = 10
    MOVE_COVER = 11


RL_ACTION_NAMES: tuple[str, ...] = tuple(choice.name.lower() for choice in RLActionChoice)
NUM_RL_ACTIONS: int = len(RLActionChoice)
RLSelectorFn = Callable[[AgentObservation, TeamInstruction, AgentMemory, np.ndarray], int]


def _pass_forward_gain(action: PassAction, observation: AgentObservation) -> float:
    dx = action.target_position.x - observation.own_position.x
    return dx if observation.attacks_positive_x else -dx


def _dribble_forward_score(action: DribbleAction, observation: AgentObservation) -> float:
    cos_x = math.cos(action.direction)
    return cos_x if observation.attacks_positive_x else -cos_x


def _offball_tactical_move(
    observation: AgentObservation,
    instruction: TeamInstruction,
    pitch: Pitch,
    slot_index: int | None,
    *,
    forward_shift_m: float,
) -> MoveAction:
    anchor = resolve_player_anchor(observation, instruction, pitch, slot_index)
    anchor_att = world_to_attacking_frame(
        anchor, observation.attacks_positive_x, pitch.length_m, pitch.width_m
    )
    shifted_att = Position2D(
        x=min(pitch.length_m - 1.5, max(1.5, anchor_att.x + forward_shift_m)),
        y=anchor_att.y,
    )
    target = attacking_frame_to_world(
        shifted_att, observation.attacks_positive_x, pitch.length_m, pitch.width_m
    )
    look_at = observation.ball.position if observation.ball is not None else pitch.center
    return move_toward(observation.own_position, pitch.clamp_position(target, margin_m=1.0), look_at)


def _add_on_ball_mappings(
    mapping: dict[RLActionChoice, Action],
    candidates: tuple[ScoredActionCandidate, ...],
    observation: AgentObservation,
) -> None:
    passes = [c for c in candidates if isinstance(c.action, PassAction)]
    if passes:
        fwd = max(passes, key=lambda c: _pass_forward_gain(c.action, observation))  # type: ignore[arg-type]
        safe = max(
            passes,
            key=lambda c: (c.factors.get("risk", 0.0) + c.factors.get("stale", 0.0), c.utility),
        )
        mapping[RLActionChoice.PASS_FORWARD] = fwd.action
        mapping[RLActionChoice.PASS_SAFE] = safe.action

    dribbles = [c for c in candidates if isinstance(c.action, DribbleAction)]
    if dribbles:
        d_fwd = max(dribbles, key=lambda c: _dribble_forward_score(c.action, observation))  # type: ignore[arg-type]
        d_safe = max(dribbles, key=lambda c: (c.factors.get("space", 0.0), c.utility))
        mapping[RLActionChoice.DRIBBLE_FORWARD] = d_fwd.action
        mapping[RLActionChoice.DRIBBLE_SAFE] = d_safe.action

    for act_cls, choice in (
        (ShootAction, RLActionChoice.SHOOT_GOAL),
        (ClearAction, RLActionChoice.CLEAR_BALL),
    ):
        matched = [c for c in candidates if isinstance(c.action, act_cls)]
        if matched:
            mapping[choice] = max(matched, key=lambda c: c.utility).action


def _add_defensive_mappings(
    mapping: dict[RLActionChoice, Action],
    candidates: tuple[ScoredActionCandidate, ...],
    observation: AgentObservation,
    instruction: TeamInstruction,
    pitch: Pitch,
    slot_index: int | None,
) -> None:
    for act_cls, choice in (
        (PressAction, RLActionChoice.PRESS_CARRIER),
        (TackleAction, RLActionChoice.TACKLE_CARRIER),
        (InterceptAction, RLActionChoice.INTERCEPT_BALL),
    ):
        matched = [c for c in candidates if isinstance(c.action, act_cls)]
        if matched:
            mapping[choice] = max(matched, key=lambda c: c.utility).action

    if observation.play_phase == MatchPlayPhase.LIVE and not observation.has_ball:
        mapping[RLActionChoice.MOVE_SUPPORT] = _offball_tactical_move(
            observation, instruction, pitch, slot_index, forward_shift_m=12.0
        )
        mapping[RLActionChoice.MOVE_COVER] = _offball_tactical_move(
            observation, instruction, pitch, slot_index, forward_shift_m=-10.0
        )


def build_rl_candidates(
    observation: AgentObservation,
    instruction: TeamInstruction,
    memory: AgentMemory,
    utility_policy: UtilityPolicy,
    gk_policy: SimpleGoalkeeperPolicy,
) -> dict[RLActionChoice, Action]:
    """Build legal concrete engine Actions keyed by RLActionChoice."""
    if observation.role == PlayerRole.GK:
        return {
            RLActionChoice.HOLD_OR_ANCHOR: gk_policy.decide_from_observation(
                observation,
                instruction,
                utility_policy.pitch,
                utility_policy.physics,
            )
        }

    candidates = utility_policy.score_candidates(observation, instruction, memory)
    mapping: dict[RLActionChoice, Action] = {}

    hold_or_move = [
        c for c in candidates if isinstance(c.action, (HoldAction, MoveAction))
    ]
    if hold_or_move:
        mapping[RLActionChoice.HOLD_OR_ANCHOR] = max(
            hold_or_move, key=lambda c: c.utility
        ).action
    else:
        mapping[RLActionChoice.HOLD_OR_ANCHOR] = max(
            candidates, key=lambda c: c.utility
        ).action

    if observation.play_phase == MatchPlayPhase.LIVE and observation.has_ball:
        _add_on_ball_mappings(mapping, candidates, observation)
    else:
        _add_defensive_mappings(
            mapping,
            candidates,
            observation,
            instruction,
            utility_policy.pitch,
            utility_policy.slot_index,
        )
    return mapping


def compute_rl_action_mask(
    observation: AgentObservation,
    instruction: TeamInstruction,
    memory: AgentMemory,
    utility_policy: UtilityPolicy,
    gk_policy: SimpleGoalkeeperPolicy,
) -> np.ndarray:
    """Return boolean legal action mask of shape (NUM_RL_ACTIONS,) for RL policies."""
    candidates = build_rl_candidates(observation, instruction, memory, utility_policy, gk_policy)
    mask = np.zeros(NUM_RL_ACTIONS, dtype=bool)
    for choice in candidates:
        mask[int(choice)] = True
    return mask


def decode_rl_action(
    choice: int | RLActionChoice,
    observation: AgentObservation,
    instruction: TeamInstruction,
    memory: AgentMemory,
    utility_policy: UtilityPolicy,
    gk_policy: SimpleGoalkeeperPolicy,
) -> tuple[Action, bool]:
    """Decode a discrete RLActionChoice into a legal simulation Action with safe fallback."""
    candidates = build_rl_candidates(observation, instruction, memory, utility_policy, gk_policy)
    try:
        key = RLActionChoice(int(choice))
    except ValueError:
        return candidates[RLActionChoice.HOLD_OR_ANCHOR], True
    if key in candidates:
        return candidates[key], False
    return candidates[RLActionChoice.HOLD_OR_ANCHOR], True


class RLPolicy:
    """ActionPolicy bridging discrete/external RL decisions to concrete simulation Actions."""

    def __init__(
        self,
        pitch: Pitch,
        physics: PhysicsConfig,
        *,
        profile: PlayerProfile | None = None,
        behaviour_profile: PlayerBehaviouralProfile | None = None,
        weights: UtilityWeightsConfig | None = None,
        slot_index: int | None = None,
        selector: RLSelectorFn | None = None,
        include_behaviour: bool = True,
    ) -> None:
        self.pitch = pitch
        self.physics = physics
        self.utility_policy = UtilityPolicy(
            pitch=pitch,
            physics=physics,
            profile=profile,
            weights=weights,
            slot_index=slot_index,
            behaviour_profile=behaviour_profile,
            include_behaviour=include_behaviour,
        )
        self.gk_policy = SimpleGoalkeeperPolicy()
        self.selector = selector
        self._pending_action: int | RLActionChoice | Action | None = None
        self.last_used_fallback: bool = False

    def set_pending_action(self, action: int | RLActionChoice | Action | None) -> None:
        """Queue an external discrete choice or concrete Action for the next engine decision."""
        self._pending_action = action

    def legal_action_mask(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> np.ndarray:
        """Return valid action mask for the supplied observation snapshot."""
        return compute_rl_action_mask(
            observation, team_instruction, memory, self.utility_policy, self.gk_policy
        )

    def select_action(
        self,
        observation: AgentObservation,
        team_instruction: TeamInstruction,
        memory: AgentMemory,
    ) -> Action:
        """Resolve queued RL action, selector output, or utility fallback cleanly."""
        queued = self._pending_action
        self._pending_action = None
        self.last_used_fallback = False

        if queued is not None and not isinstance(queued, (int, RLActionChoice, np.integer)):
            return queued

        if queued is not None:
            action, fallback = decode_rl_action(
                int(queued),
                observation,
                team_instruction,
                memory,
                self.utility_policy,
                self.gk_policy,
            )
            self.last_used_fallback = fallback
            return action

        if self.selector is not None:
            mask = self.legal_action_mask(observation, team_instruction, memory)
            chosen = self.selector(observation, team_instruction, memory, mask)
            action, fallback = decode_rl_action(
                chosen,
                observation,
                team_instruction,
                memory,
                self.utility_policy,
                self.gk_policy,
            )
            self.last_used_fallback = fallback
            return action

        return self.utility_policy.select_action(observation, team_instruction, memory)
