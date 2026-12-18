"""Multi-seed headless match trace execution and lineup binding for Step 18 evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math

from agents.player_agent import (
    PlayerAgent,
    create_baseline_agents,
    create_imitation_agents,
    create_utility_agents,
)
from player_model.behaviour.extractor import classify_pitch_zone
from player_model.behaviour.schemas import (
    BehaviouralConfig,
    BehaviouralDataset,
    PassDirectionBin,
    PassLengthBin,
    PlayerBehaviouralProfile,
)
from player_model.normalization.percentiles import role_group_for
from player_model.profiles.schemas import PlayerProfile
from simulation.actions.schemas import Action, ActionType, PassAction, ShootAction
from simulation.ball_state import BallPossessionState
from simulation.config import SimulationConfig
from simulation.coordinates import Position2D, world_to_attacking_frame
from simulation.engine import SimulationEngine, TickResult
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.pitch import Pitch
from simulation.player_state import PlayerAvailability, PlayerRole, PlayerState
from simulation.replay.period_transition import (
    pick_kickoff_taker,
    place_kickoff_taker_at_center,
    prepare_second_half_world,
)
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import ReplayRecorder
from simulation.replay.schemas import ReproducibilityMetadata
from simulation.run_match import count_boundary_violations, has_illegal_possession
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    WorldState,
    create_kickoff_world_state,
)
from tactics.controller import create_team_controllers
from tactics.formations import create_twenty_two_players
from training.evaluation.schemas import (
    FidelityEvaluationConfig,
    MatchSimulationValidityReport,
    PolicyVariant,
    SimulatedPlayerMetrics,
)
from training.imitation.model import ActionImitationNet
from training.mappo.networks import MAPPOActorNet
from training.mappo.policy import create_mappo_agents

_SIM_ACTION_MAP: dict[ActionType, str] = {
    ActionType.PASS: "pass",
    ActionType.DRIBBLE: "dribble",
    ActionType.SHOOT: "shoot",
    ActionType.CLEAR: "clear",
}
_BEH_CFG = BehaviouralConfig()


@dataclass
class PlayerSimAccumulator:
    """Mutable per-player decision and spatial accumulator across evaluation seeds."""

    player_id: str
    reference_player_id: str | None
    role: PlayerRole
    on_ball_counts: Counter[str] = field(default_factory=Counter)
    pass_dir_counts: Counter[str] = field(default_factory=Counter)
    pass_len_counts: Counter[str] = field(default_factory=Counter)
    zone_counts: Counter[str] = field(default_factory=Counter)
    xs_m: list[float] = field(default_factory=list)
    abs_ys_m: list[float] = field(default_factory=list)
    shot_distances_m: list[float] = field(default_factory=list)
    shot_locations: list[Position2D] = field(default_factory=list)
    total_decisions: int = 0
    off_ball_decisions: int = 0
    press_decisions: int = 0


@dataclass
class MatchRunCollector:
    """Collected multi-seed validity, tactical, and per-player simulation statistics."""

    reports: list[MatchSimulationValidityReport]
    player_accumulators: dict[str, PlayerSimAccumulator]


def assign_reference_lineups(
    players: Sequence[PlayerState],
    *,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    reference_dataset: BehaviouralDataset | None = None,
) -> tuple[
    dict[str, str],
    dict[str, PlayerProfile],
    dict[str, PlayerBehaviouralProfile],
]:
    """Bind 22 simulation slots to reference players by exact role/group without per-team reuse."""
    beh_candidates = list(reference_dataset.player_profiles) if reference_dataset is not None else []
    beh_candidates.sort(key=lambda p: (-p.decision_count, p.player_id))

    stat_by_pid = dict(stat_profiles) if stat_profiles is not None else {}
    sim_to_ref: dict[str, str] = {}
    bound_stats: dict[str, PlayerProfile] = {}
    bound_beh: dict[str, PlayerBehaviouralProfile] = {}

    by_team: dict[str, list[PlayerState]] = defaultdict(list)
    for player in sorted(players, key=lambda p: (p.team_id, p.player_id)):
        by_team[player.team_id].append(player)

    for team_players in by_team.values():
        used_refs: set[str] = set()
        for sim_p in team_players:
            chosen_beh = _pick_best_reference(sim_p.role, beh_candidates, used_refs)
            if chosen_beh is not None:
                used_refs.add(chosen_beh.player_id)
                sim_to_ref[sim_p.player_id] = chosen_beh.player_id
                bound_beh[sim_p.player_id] = chosen_beh.model_copy(
                    update={"player_id": sim_p.player_id, "canonical_role": sim_p.role}
                )
                stat = stat_by_pid.get(chosen_beh.player_id)
                if stat is not None:
                    bound_stats[sim_p.player_id] = stat.model_copy(
                        update={"player_id": sim_p.player_id, "canonical_role": sim_p.role}
                    )
            elif stat_by_pid:
                stat = _pick_best_stat_reference(sim_p.role, stat_by_pid, used_refs)
                if stat is not None:
                    used_refs.add(stat.player_id)
                    sim_to_ref[sim_p.player_id] = stat.player_id
                    bound_stats[sim_p.player_id] = stat.model_copy(
                        update={"player_id": sim_p.player_id, "canonical_role": sim_p.role}
                    )
    return sim_to_ref, bound_stats, bound_beh


def _pick_best_reference(
    role: PlayerRole,
    candidates: Sequence[PlayerBehaviouralProfile],
    used: set[str],
) -> PlayerBehaviouralProfile | None:
    target_group = role_group_for(role)
    for match_level in (
        lambda p: p.canonical_role == role,
        lambda p: role_group_for(p.canonical_role) == target_group,
        lambda p: True,
    ):
        for cand in candidates:
            if cand.player_id not in used and match_level(cand):
                return cand
    return None


def _pick_best_stat_reference(
    role: PlayerRole,
    stat_by_pid: Mapping[str, PlayerProfile],
    used: set[str],
) -> PlayerProfile | None:
    target_group = role_group_for(role)
    ordered = sorted(stat_by_pid.values(), key=lambda p: (-p.minutes_played, p.player_id))
    for match_level in (
        lambda p: p.canonical_role == role,
        lambda p: role_group_for(p.canonical_role) == target_group,
        lambda p: True,
    ):
        for cand in ordered:
            if cand.player_id not in used and match_level(cand):
                return cand
    return None


def _build_agents_for_variant(
    variant: PolicyVariant,
    players: tuple[PlayerState, ...],
    pitch: Pitch,
    config: SimulationConfig,
    bound_stats: Mapping[str, PlayerProfile],
    bound_beh: Mapping[str, PlayerBehaviouralProfile],
    imitation_model: ActionImitationNet | None,
    eval_config: FidelityEvaluationConfig,
    seed: int,
    mappo_actor: MAPPOActorNet | None = None,
) -> dict[str, PlayerAgent]:
    if variant == PolicyVariant.RULE_BASED:
        return create_baseline_agents(players, pitch=pitch, physics=config.physics)
    if variant == PolicyVariant.ROLE_ONLY_UTILITY:
        return create_utility_agents(players, pitch=pitch, physics=config.physics)
    if variant == PolicyVariant.STATS_ONLY_UTILITY:
        return create_utility_agents(
            players,
            pitch=pitch,
            profiles=bound_stats or None,
            physics=config.physics,
            include_behaviour=False,
        )
    if variant == PolicyVariant.FULL_UTILITY:
        return create_utility_agents(
            players,
            pitch=pitch,
            profiles=bound_stats or None,
            behaviour_profiles=bound_beh or None,
            physics=config.physics,
            include_behaviour=True,
        )
    if variant == PolicyVariant.MAPPO:
        if mappo_actor is None:
            raise ValueError("PolicyVariant 'mappo' requires a trained MAPPOActorNet.")
        return create_mappo_agents(
            players,
            pitch=pitch,
            actor=mappo_actor,
            profiles=bound_stats or None,
            behaviour_profiles=bound_beh or None,
            physics=config.physics,
            stochastic=eval_config.stochastic_imitation,
            seed=seed,
            include_behaviour=True,
        )
    if imitation_model is None:
        raise ValueError(f"PolicyVariant {variant.value!r} requires a trained ActionImitationNet.")
    blend = 0.0 if variant == PolicyVariant.IMITATION else float(eval_config.prior_blend_weight)
    return create_imitation_agents(
        players,
        pitch=pitch,
        model=imitation_model,
        profiles=bound_stats or None,
        behaviour_profiles=bound_beh or None,
        physics=config.physics,
        prior_blend_weight=blend,
        stochastic=eval_config.stochastic_imitation,
        seed=seed,
        include_behaviour=True,
    )


def _record_decision(
    acc: PlayerSimAccumulator,
    player: PlayerState,
    action: Action,
    attacks_positive_x: bool,
    had_ball: bool,
    is_live: bool,
    pitch: Pitch,
) -> None:
    att_pos = world_to_attacking_frame(
        player.position, attacks_positive_x, pitch.length_m, pitch.width_m
    )
    mid_y = pitch.width_m / 2.0
    acc.total_decisions += 1
    acc.xs_m.append(att_pos.x)
    acc.abs_ys_m.append(abs(att_pos.y - mid_y))
    acc.zone_counts[classify_pitch_zone(att_pos.x, att_pos.y).value] += 1

    if not had_ball and action.action_type in {
        ActionType.PRESS,
        ActionType.TACKLE,
        ActionType.INTERCEPT,
        ActionType.MOVE,
    }:
        acc.off_ball_decisions += 1
        if action.action_type == ActionType.PRESS:
            acc.press_decisions += 1
        return

    if not (had_ball and is_live):
        return
    cls_name = _SIM_ACTION_MAP.get(action.action_type)
    if cls_name is None:
        return
    acc.on_ball_counts[cls_name] += 1
    if isinstance(action, PassAction):
        end_att = world_to_attacking_frame(
            action.target_position, attacks_positive_x, pitch.length_m, pitch.width_m
        )
        dx = end_att.x - att_pos.x
        dy = end_att.y - att_pos.y
        dist_m = math.hypot(dx, dy)
        dir_bin = (
            PassDirectionBin.FORWARD
            if dx >= _BEH_CFG.forward_dx_threshold_m
            else (PassDirectionBin.BACKWARD if dx <= _BEH_CFG.backward_dx_threshold_m else PassDirectionBin.SQUARE)
        )
        len_bin = (
            PassLengthBin.SHORT
            if dist_m < _BEH_CFG.short_pass_max_m
            else (PassLengthBin.LONG if dist_m >= _BEH_CFG.long_pass_min_m else PassLengthBin.MEDIUM)
        )
        acc.pass_dir_counts[dir_bin.value] += 1
        acc.pass_len_counts[len_bin.value] += 1
    elif isinstance(action, ShootAction):
        dist_goal = math.hypot(pitch.length_m - att_pos.x, mid_y - att_pos.y)
        acc.shot_distances_m.append(dist_goal)
        acc.shot_locations.append(att_pos)


def _team_compactness_m(world: WorldState) -> float:
    spreads: list[float] = []
    for team_id in (world.home_team_id, world.away_team_id):
        outfield_x = [
            p.x
            for p in world.players_for_team(team_id)
            if p.role != PlayerRole.GK and p.availability == PlayerAvailability.AVAILABLE
        ]
        if len(outfield_x) >= 2:
            spreads.append(max(outfield_x) - min(outfield_x))
    return (sum(spreads) / len(spreads)) if spreads else 0.0


def run_variant_matches(
    variant: PolicyVariant,
    *,
    eval_config: FidelityEvaluationConfig,
    sim_config: SimulationConfig | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    reference_dataset: BehaviouralDataset | None = None,
    imitation_model: ActionImitationNet | None = None,
    mappo_actor: MAPPOActorNet | None = None,
) -> MatchRunCollector:
    """Execute frozen multi-seed autonomous matches and collect validity & behaviour traces."""
    base_sim = sim_config or SimulationConfig()
    pitch = Pitch(config=base_sim.pitch)
    base_players = create_twenty_two_players(
        "home",
        "away",
        pitch=pitch,
        home_formation=eval_config.home_formation,
        away_formation=eval_config.away_formation,
    )
    sim_to_ref, bound_stats, bound_beh = assign_reference_lineups(
        base_players, stat_profiles=stat_profiles, reference_dataset=reference_dataset
    )
    accumulators = {
        p.player_id: PlayerSimAccumulator(
            player_id=p.player_id,
            reference_player_id=sim_to_ref.get(p.player_id),
            role=p.role,
        )
        for p in base_players
    }
    reports: list[MatchSimulationValidityReport] = []

    for seed in eval_config.seeds:
        cfg = base_sim.model_copy(update={"seed": seed})
        taker = pick_kickoff_taker(base_players, "home", pitch)
        players = place_kickoff_taker_at_center(base_players, taker.player_id, pitch)
        initial_world = create_kickoff_world_state(
            match_id=f"fidelity_{variant.value}_{seed}",
            home_team_id="home",
            away_team_id="away",
            players=players,
            pitch=pitch,
            taker_id=taker.player_id,
            nominal_half_seconds=eval_config.nominal_half_seconds,
        )
        agents = _build_agents_for_variant(
            variant,
            players,
            pitch,
            cfg,
            bound_stats,
            bound_beh,
            imitation_model,
            eval_config,
            seed,
            mappo_actor=mappo_actor,
        )
        ctrl_profiles = (
            {pid: prof for pid, prof in bound_stats.items() if pid.startswith("home_")}
            if variant != PolicyVariant.ROLE_ONLY_UTILITY and variant != PolicyVariant.RULE_BASED
            else None
        )
        ctrl_away = (
            {pid: prof for pid, prof in bound_stats.items() if pid.startswith("away_")}
            if ctrl_profiles is not None
            else None
        )
        controllers = (
            create_team_controllers(
                "home", "away", config=cfg, pitch=pitch, home_profiles=ctrl_profiles, away_profiles=ctrl_away
            )
            if eval_config.use_tactical_controllers
            else None
        )
        engine = SimulationEngine(
            initial_world=initial_world,
            agents=agents,
            config=cfg,
            pitch=pitch,
            controllers=controllers,
        )
        recorder = None
        if eval_config.verify_replay:
            meta = ReproducibilityMetadata(
                match_id=initial_world.match_id,
                seed=seed,
                engine_version=cfg.engine_version,
                physics_config_version=cfg.physics_config_version,
                dt_seconds=cfg.timing.dt_seconds,
                home_team_id="home",
                away_team_id="away",
                home_formation=eval_config.home_formation,
                away_formation=eval_config.away_formation,
                home_lineup=tuple(p.player_id for p in players if p.team_id == "home"),
                away_lineup=tuple(p.player_id for p in players if p.team_id == "away"),
                policy_versions={"variant": variant.value},
                config=cfg,
            )
            recorder = ReplayRecorder(meta, initial_world)

        reports.append(
            _step_single_match(
                seed=seed,
                engine=engine,
                pitch=pitch,
                eval_config=eval_config,
                accumulators=accumulators,
                recorder=recorder,
            )
        )
    return MatchRunCollector(reports=reports, player_accumulators=accumulators)


def _step_single_match(
    *,
    seed: int,
    engine: SimulationEngine,
    pitch: Pitch,
    eval_config: FidelityEvaluationConfig,
    accumulators: dict[str, PlayerSimAccumulator],
    recorder: ReplayRecorder | None,
) -> MatchSimulationValidityReport:
    illegal_pos = 0
    boundary_viol = 0
    shots = 0
    goals = 0
    passes_attempted = 0
    passes_completed = 0
    home_poss_ticks = 0
    poss_ticks_total = 0
    compactness_samples: list[float] = []
    pending_pass: tuple[str, str] | None = None
    ticks = 0

    for _ in range(eval_config.max_ticks_per_match):
        if engine.world.play_phase == MatchPlayPhase.FULL_TIME:
            break
        pre_events: tuple[MatchEvent, ...] = ()
        second_half = False
        if engine.world.clock.period == MatchPeriod.HALF_TIME:
            clk = prepare_second_half_world(
                engine.world, pitch, eval_config.home_formation, eval_config.away_formation
            )
            engine.apply_external_world_update(clk.world)
            pre_events = clk.events
            second_half = True

        snap_before = engine.world
        step_tick = snap_before.tick
        res: TickResult = engine.step()
        ticks += 1
        if recorder is not None:
            recorder.record_tick(
                tick=step_tick,
                result=res,
                active_instructions=engine.active_instructions,
                pre_step_events=pre_events,
                second_half_started=second_half,
            )

        if has_illegal_possession(res.world):
            illegal_pos += 1
        boundary_viol += count_boundary_violations(res.world, pitch)

        if res.world.ball.owner_id is not None:
            owner = res.world.get_player(res.world.ball.owner_id)
            if owner is not None:
                poss_ticks_total += 1
                if owner.team_id == "home":
                    home_poss_ticks += 1
                if pending_pass is not None:
                    passer_id, passer_team = pending_pass
                    if owner.player_id != passer_id:
                        if owner.team_id == passer_team:
                            passes_completed += 1
                        pending_pass = None
        elif res.world.ball.possession_state == BallPossessionState.DEAD:
            pending_pass = None

        for ev in res.events:
            if ev.event_type == MatchEventType.SHOT:
                shots += 1
                pending_pass = None
            elif ev.event_type == MatchEventType.GOAL:
                goals += 1
                pending_pass = None
            elif ev.event_type == MatchEventType.PASS and ev.player_id and ev.team_id:
                if snap_before.play_phase == MatchPlayPhase.LIVE:
                    passes_attempted += 1
                    pending_pass = (ev.player_id, ev.team_id)

        if step_tick % 4 == 0:
            compactness_samples.append(_team_compactness_m(res.world))

        is_live = snap_before.play_phase == MatchPlayPhase.LIVE
        for pid in res.decision_player_ids:
            p_before = snap_before.get_player(pid)
            act = res.proposed_actions.get(pid)
            if p_before is None or act is None:
                continue
            _record_decision(
                accumulators[pid],
                p_before,
                act,
                snap_before.team_attacks_positive_x(p_before.team_id),
                snap_before.ball.owner_id == pid,
                is_live,
                pitch,
            )

    replay_verified = False
    mismatch_count = 0
    if recorder is not None:
        verify_res = replay_recorded_match(recorder.finalize(engine.world))
        replay_verified = verify_res.matched
        mismatch_count = 0 if verify_res.matched else 1

    sim_minutes = max(1e-3, engine.world.simulation_time_seconds / 60.0)
    scale90 = 90.0 / sim_minutes
    pass_rate = (passes_completed / passes_attempted) if passes_attempted > 0 else 0.0
    home_poss = (home_poss_ticks / poss_ticks_total) if poss_ticks_total > 0 else 0.5
    return MatchSimulationValidityReport(
        seed=seed,
        ticks_executed=ticks,
        sim_minutes=sim_minutes,
        illegal_possession_states=illegal_pos,
        boundary_violations=boundary_viol,
        replay_verified=replay_verified,
        replay_mismatch_count=mismatch_count,
        shots=shots,
        goals=goals,
        shots_per90=shots * scale90,
        goals_per90=goals * scale90,
        passes_attempted=passes_attempted,
        passes_completed=passes_completed,
        pass_completion_rate=pass_rate,
        home_possession_share=home_poss,
        team_compactness_mean_m=(
            sum(compactness_samples) / len(compactness_samples) if compactness_samples else 0.0
        ),
    )


def finalize_player_metrics(
    accumulators: Mapping[str, PlayerSimAccumulator],
) -> dict[str, SimulatedPlayerMetrics]:
    """Convert raw multi-seed player accumulators into immutable SimulatedPlayerMetrics."""
    out: dict[str, SimulatedPlayerMetrics] = {}
    for pid, acc in sorted(accumulators.items()):
        on_ball_total = sum(acc.on_ball_counts.values())
        pass_dir_tot = sum(acc.pass_dir_counts.values())
        pass_len_tot = sum(acc.pass_len_counts.values())
        zone_tot = sum(acc.zone_counts.values())
        out[pid] = SimulatedPlayerMetrics(
            player_id=pid,
            reference_player_id=acc.reference_player_id,
            role=acc.role,
            on_ball_decisions=on_ball_total,
            total_decisions=acc.total_decisions,
            pass_count=acc.on_ball_counts.get("pass", 0),
            dribble_count=acc.on_ball_counts.get("dribble", 0),
            shot_count=acc.on_ball_counts.get("shoot", 0),
            clear_count=acc.on_ball_counts.get("clear", 0),
            press_count=acc.press_decisions,
            on_ball_action_distribution=(
                {k: v / on_ball_total for k, v in sorted(acc.on_ball_counts.items())}
                if on_ball_total > 0
                else {}
            ),
            pass_direction_distribution=(
                {k: v / pass_dir_tot for k, v in sorted(acc.pass_dir_counts.items())}
                if pass_dir_tot > 0
                else {}
            ),
            pass_length_distribution=(
                {k: v / pass_len_tot for k, v in sorted(acc.pass_len_counts.items())}
                if pass_len_tot > 0
                else {}
            ),
            zone_distribution=(
                {k: v / zone_tot for k, v in sorted(acc.zone_counts.items())}
                if zone_tot > 0
                else {}
            ),
            shot_distances_m=tuple(acc.shot_distances_m),
            shot_locations=tuple(acc.shot_locations),
            forward_pass_rate=(
                acc.pass_dir_counts.get("forward", 0) / pass_dir_tot if pass_dir_tot > 0 else None
            ),
            dribble_frequency=(
                acc.on_ball_counts.get("dribble", 0) / on_ball_total if on_ball_total > 0 else None
            ),
            shooting_tendency=(
                acc.on_ball_counts.get("shoot", 0) / on_ball_total if on_ball_total > 0 else None
            ),
            pressing_share=(
                acc.press_decisions / acc.off_ball_decisions if acc.off_ball_decisions > 0 else None
            ),
            mean_action_x_m=(sum(acc.xs_m) / len(acc.xs_m)) if acc.xs_m else None,
            mean_abs_width_offset_m=(
                sum(acc.abs_ys_m) / len(acc.abs_ys_m) if acc.abs_ys_m else None
            ),
        )
    return out
