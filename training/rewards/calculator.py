"""Stateful reward computation enforcing §12.1–§12.5 safeguards and event deduplication."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math

import numpy as np

from simulation.actions.schemas import Action, ActionType
from simulation.ball_state import BallPossessionState
from simulation.coordinates import distance_2d, world_to_attacking_frame
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.physics.possession import BallContactRecord, ContactOutcome
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.world_state import MatchPlayPhase, WorldState
from tactics.instructions import TeamInstruction
from training.rewards.schemas import (
    RewardComponentBreakdown,
    RewardWeightsConfig,
    StepRewardResult,
)


def compute_behaviour_kl_penalty(
    agent_probs: np.ndarray,
    reference_probs: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    smoothing: float = 1e-4,
) -> float:
    """Compute D_KL(pi_agent || pi_ref) over valid discrete actions with additive smoothing."""
    p = np.asarray(agent_probs, dtype=np.float64).copy()
    q = np.asarray(reference_probs, dtype=np.float64).copy()
    if p.shape != q.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("agent_probs and reference_probs must share non-empty 1D shape.")
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if not np.any(mask):
            return 0.0
        p = np.where(mask, p, 0.0)
        q = np.where(mask, q, 0.0)
    p = np.maximum(p, 0.0) + smoothing
    q = np.maximum(q, 0.0) + smoothing
    if valid_mask is not None:
        p = np.where(valid_mask, p, 0.0)
        q = np.where(valid_mask, q, 0.0)
    p_sum, q_sum = float(p.sum()), float(q.sum())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0
    p /= p_sum
    q /= q_sum
    active = p > 0.0
    kl = float(np.sum(p[active] * np.log(p[active] / q[active])))
    return max(0.0, kl)


class RewardCalculator:
    """Compute deduplicated event rewards and dt-scaled continuous rates per §12.5."""

    def __init__(
        self,
        config: RewardWeightsConfig | None = None,
        pitch: Pitch | None = None,
    ) -> None:
        self.config = config or RewardWeightsConfig()
        self.pitch = pitch or Pitch()
        self.seen_event_ids: set[str] = set()
        self._pending_pass: tuple[str, str, float, str] | None = None
        self.episode_totals: dict[str, RewardComponentBreakdown] = {}

    def reset(self, agent_ids: Sequence[str] | None = None) -> None:
        """Reset episode deduplication keys, pass tracker, and component accumulators."""
        self.seen_event_ids.clear()
        self._pending_pass = None
        self.episode_totals = {aid: RewardComponentBreakdown() for aid in (agent_ids or ())}

    def _claim_key(self, key: str) -> bool:
        if key in self.seen_event_ids:
            return False
        self.seen_event_ids.add(key)
        return True

    def _apply_event_rewards(
        self,
        events: Sequence[MatchEvent],
        world_before: WorldState,
        delta_map: dict[str, dict[str, float]],
        processed_ids: list[str],
    ) -> None:
        cfg = self.config
        for ev in events:
            if not self._claim_key(ev.event_id):
                continue
            processed_ids.append(ev.event_id)

            if ev.event_type == MatchEventType.GOAL and ev.team_id is not None:
                self._pending_pass = None
                for p in world_before.players:
                    if p.team_id == ev.team_id:
                        delta_map[p.player_id]["team_goal"] += cfg.team_goal * cfg.team_event_scale
                    else:
                        delta_map[p.player_id]["team_goal"] += (
                            cfg.team_concede * cfg.team_event_scale
                        )
            elif ev.event_type == MatchEventType.PASS and ev.player_id and ev.team_id:
                gain = 0.0
                if ev.start_position is not None and ev.end_position is not None:
                    dx = ev.end_position.x - ev.start_position.x
                    gain = dx if world_before.team_attacks_positive_x(ev.team_id) else -dx
                self._pending_pass = (ev.player_id, ev.team_id, gain, ev.event_id)
            elif ev.event_type == MatchEventType.SHOT and ev.player_id and ev.team_id:
                self._pending_pass = None
                self._score_shot_event(ev, world_before, delta_map)
            elif ev.event_type == MatchEventType.ACTION_REJECTED and ev.player_id:
                delta_map[ev.player_id]["individual_risk_penalty"] += cfg.risky_or_rejected_action
            elif ev.event_type in {
                MatchEventType.THROW_IN,
                MatchEventType.CORNER_KICK,
                MatchEventType.GOAL_KICK,
            }:
                self._pending_pass = None

    def _score_shot_event(
        self,
        ev: MatchEvent,
        world_before: WorldState,
        delta_map: dict[str, dict[str, float]],
    ) -> None:
        assert ev.player_id is not None and ev.team_id is not None
        player = world_before.get_player(ev.player_id)
        if player is None:
            return
        cfg = self.config
        goal_x = (
            self.pitch.length_m if world_before.team_attacks_positive_x(ev.team_id) else 0.0
        )
        goal_pos = self.pitch.center.model_copy(update={"x": goal_x})
        dist = distance_2d(ev.start_position or player.position, goal_pos)
        att_pos = world_to_attacking_frame(
            ev.start_position or player.position,
            world_before.team_attacks_positive_x(ev.team_id),
            self.pitch.length_m,
            self.pitch.width_m,
        )
        angle = abs(
            math.atan2(
                att_pos.y - (self.pitch.width_m / 2.0),
                max(1e-3, self.pitch.length_m - att_pos.x),
            )
        )
        if dist <= cfg.high_quality_shot_max_dist_m and angle <= cfg.high_quality_shot_max_angle_rad:
            delta_map[ev.player_id]["individual_chance"] += cfg.high_quality_chance
        elif player.role in {PlayerRole.GK, PlayerRole.CB} and dist > cfg.high_quality_shot_max_dist_m:
            delta_map[ev.player_id]["individual_risk_penalty"] += cfg.risky_or_rejected_action

    def _apply_possession_events(
        self,
        world_before: WorldState,
        world_after: WorldState,
        contacts: Sequence[BallContactRecord],
        delta_map: dict[str, dict[str, float]],
    ) -> None:
        cfg = self.config
        owner_before = (
            world_before.get_player(world_before.ball.owner_id)
            if world_before.ball.owner_id is not None
            else None
        )
        owner_after = (
            world_after.get_player(world_after.ball.owner_id)
            if world_after.ball.owner_id is not None
            else None
        )
        if self._pending_pass is not None and owner_after is not None:
            passer_id, passer_team, gain_m, pass_evt_id = self._pending_pass
            if owner_after.player_id != passer_id:
                if owner_after.team_id == passer_team:
                    if gain_m >= cfg.progressive_pass_min_gain_m and self._claim_key(
                        f"prog_pass:{pass_evt_id}"
                    ):
                        delta_map[passer_id]["individual_progressive_pass"] += cfg.progressive_pass
                else:
                    if self._claim_key(f"interception:{pass_evt_id}"):
                        delta_map[owner_after.player_id]["individual_defense"] += cfg.interception
                        delta_map[passer_id]["individual_turnover"] += cfg.possession_loss
                self._pending_pass = None

        if owner_before is not None and owner_after is not None and owner_before.team_id != owner_after.team_id:
            if self._claim_key(f"tackle:{world_before.tick}:{owner_after.player_id}"):
                delta_map[owner_after.player_id]["individual_defense"] += cfg.successful_tackle
            if self._claim_key(f"turnover:{world_before.tick}:{owner_before.player_id}"):
                delta_map[owner_before.player_id]["individual_turnover"] += cfg.possession_loss
        elif owner_before is None and world_before.ball.possession_state == BallPossessionState.IN_FLIGHT:
            origin = world_before.ball.action_origin
            if origin is not None:
                for contact in contacts:
                    if (
                        contact.player_id
                        and contact.team_id
                        and contact.team_id != origin.team_id
                        and contact.outcome in {ContactOutcome.CONTROLLED, ContactOutcome.DEFLECTED}
                        and self._claim_key(f"deflect_int:{world_before.tick}:{contact.player_id}")
                    ):
                        delta_map[contact.player_id]["individual_defense"] += cfg.interception

        if world_after.ball.possession_state == BallPossessionState.DEAD:
            self._pending_pass = None

    def _apply_team_progression(
        self,
        world_before: WorldState,
        world_after: WorldState,
        delta_map: dict[str, dict[str, float]],
    ) -> None:
        cfg = self.config
        if cfg.team_progression_per_meter <= 0.0:
            return
        owner_b = (
            world_before.get_player(world_before.ball.owner_id)
            if world_before.ball.owner_id is not None
            else None
        )
        owner_a = (
            world_after.get_player(world_after.ball.owner_id)
            if world_after.ball.owner_id is not None
            else None
        )
        if owner_b is None or owner_a is None or owner_b.team_id != owner_a.team_id:
            return
        att_pos = world_before.team_attacks_positive_x(owner_a.team_id)
        bx0 = world_to_attacking_frame(
            world_before.ball.position, att_pos, self.pitch.length_m, self.pitch.width_m
        ).x
        bx1 = world_to_attacking_frame(
            world_after.ball.position, att_pos, self.pitch.length_m, self.pitch.width_m
        ).x
        prog_r = cfg.team_progression_per_meter * (bx1 - bx0) * cfg.team_event_scale
        for p in world_after.players:
            if p.team_id == owner_a.team_id:
                delta_map[p.player_id]["team_progression"] += prog_r

    def _apply_continuous_rates(
        self,
        world_before: WorldState,
        world_after: WorldState,
        elapsed_seconds: float,
        instructions: Mapping[str, TeamInstruction],
        proposed_actions: Mapping[str, Action],
        delta_map: dict[str, dict[str, float]],
    ) -> None:
        if world_before.play_phase != MatchPlayPhase.LIVE or elapsed_seconds <= 0.0:
            return
        cfg = self.config
        self._apply_team_progression(world_before, world_after, delta_map)
        opp_poss_team = (
            world_before.get_player(world_before.ball.owner_id).team_id  # type: ignore[union-attr]
            if world_before.ball.owner_id is not None and world_before.get_player(world_before.ball.owner_id) is not None
            else None
        )
        for p in world_after.players:
            if p.role == PlayerRole.GK:
                continue
            instr = instructions.get(p.team_id)
            role_instr = instr.role_assignments.get(p.player_id) if instr is not None else None
            if role_instr is not None and role_instr.anchor_position is not None:
                score = max(
                    0.0,
                    1.0 - distance_2d(p.position, role_instr.anchor_position) / cfg.role_positioning_scale_m,
                )
                delta_map[p.player_id]["continuous_positioning"] += (
                    cfg.role_positioning_per_sec * score * elapsed_seconds
                )
            if opp_poss_team is not None and p.team_id != opp_poss_team:
                act = proposed_actions.get(p.player_id)
                ball_dist = distance_2d(p.position, world_after.ball.position)
                if (act is not None and act.action_type == ActionType.PRESS) or (
                    ball_dist <= cfg.pressing_distance_m
                ):
                    delta_map[p.player_id]["continuous_pressing"] += (
                        cfg.pressing_per_sec * elapsed_seconds
                    )

    def evaluate_tick(
        self,
        *,
        world_before: WorldState,
        world_after: WorldState,
        events: Sequence[MatchEvent],
        contacts: Sequence[BallContactRecord],
        instructions: Mapping[str, TeamInstruction],
        proposed_actions: Mapping[str, Action],
        elapsed_seconds: float,
        agent_ids: Sequence[str],
        behaviour_kl_by_agent: Mapping[str, float] | None = None,
    ) -> StepRewardResult:
        """Compute itemized step rewards across one physics tick with full safeguards."""
        delta_map: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        processed_ids: list[str] = []

        self._apply_event_rewards(events, world_before, delta_map, processed_ids)
        self._apply_possession_events(world_before, world_after, contacts, delta_map)
        self._apply_continuous_rates(
            world_before,
            world_after,
            elapsed_seconds,
            instructions,
            proposed_actions,
            delta_map,
        )

        kl_map = behaviour_kl_by_agent or {}
        for aid in agent_ids:
            if aid in kl_map and self.config.behaviour_kl_coef > 0.0:
                delta_map[aid]["behaviour_kl"] += -self.config.behaviour_kl_coef * float(kl_map[aid])

        breakdowns: dict[str, RewardComponentBreakdown] = {}
        rewards: dict[str, float] = {}
        for aid in agent_ids:
            fields = delta_map.get(aid, {})
            bd = RewardComponentBreakdown(
                team_goal=float(fields.get("team_goal", 0.0)),
                team_progression=float(fields.get("team_progression", 0.0)),
                individual_progressive_pass=float(fields.get("individual_progressive_pass", 0.0)),
                individual_defense=float(fields.get("individual_defense", 0.0)),
                individual_chance=float(fields.get("individual_chance", 0.0)),
                individual_turnover=float(fields.get("individual_turnover", 0.0)),
                individual_risk_penalty=float(fields.get("individual_risk_penalty", 0.0)),
                continuous_positioning=float(fields.get("continuous_positioning", 0.0)),
                continuous_pressing=float(fields.get("continuous_pressing", 0.0)),
                behaviour_kl=float(fields.get("behaviour_kl", 0.0)),
            )
            breakdowns[aid] = bd
            rewards[aid] = bd.total
            prev = self.episode_totals.get(aid, RewardComponentBreakdown())
            self.episode_totals[aid] = prev.merged(bd)

        return StepRewardResult(
            rewards=rewards,
            breakdowns=breakdowns,
            processed_event_ids=tuple(processed_ids),
        )
