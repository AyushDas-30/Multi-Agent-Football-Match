"""Multi-metric behavioural fidelity & realism evaluation suite (§20, §25)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math

from player_model.behaviour.schemas import (
    BehaviouralActionLabel,
    BehaviouralDataset,
    CoarseDecisionClass,
    ContextualBehaviourExample,
    PitchZone,
)
from player_model.normalization.percentiles import role_group_for
from player_model.profiles.schemas import PlayerProfile
from simulation.config import SimulationConfig
from simulation.coordinates import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS
from training.evaluation.metrics import (
    compute_confidence_interval,
    distribution_jsd,
    earth_movers_distance_1d,
    pearson_correlation,
    smoothed_kl_divergence,
)
from training.evaluation.runner import (
    MatchRunCollector,
    finalize_player_metrics,
    run_variant_matches,
)
from training.evaluation.schemas import (
    BehaviouralFidelityMetrics,
    ComparativeFidelityReport,
    FidelityEvaluationConfig,
    PolicyVariant,
    RealismThresholdConfig,
    SimulatedPlayerMetrics,
    VariantEvaluationResult,
)
from training.imitation.model import ActionImitationNet
from training.mappo.networks import MAPPOActorNet

_ACTION_KEYS = ("pass", "dribble", "shoot", "clear")
_PASS_DIR_KEYS = ("forward", "square", "backward")
_PASS_LEN_KEYS = ("short", "medium", "long")
_ZONE_KEYS = tuple(zone.value for zone in PitchZone)
_ON_BALL_CLASSES = {
    CoarseDecisionClass.PASS,
    CoarseDecisionClass.DRIBBLE,
    CoarseDecisionClass.SHOOT,
    CoarseDecisionClass.CLEAR,
}


@dataclass
class _RefSummary:
    on_ball_total: int = 0
    action_counts: Counter[str] = field(default_factory=Counter)
    pass_dir_counts: Counter[str] = field(default_factory=Counter)
    pass_len_counts: Counter[str] = field(default_factory=Counter)
    zone_counts: Counter[str] = field(default_factory=Counter)
    xs_m: list[float] = field(default_factory=list)
    abs_ys_m: list[float] = field(default_factory=list)
    shot_distances_m: list[float] = field(default_factory=list)
    off_ball_def_total: int = 0
    press_count: int = 0
    role_action_counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    player_action_counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    player_pass_dirs: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    player_xs: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


def _normalize_counter(counts: Counter[str]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {k: v / float(total) for k, v in sorted(counts.items())}


def _summarize_reference_examples(examples: Sequence[ContextualBehaviourExample]) -> _RefSummary:
    summary = _RefSummary()
    mid_y = PITCH_WIDTH_METERS / 2.0
    for ex in examples:
        summary.xs_m.append(ex.start_x_m)
        summary.abs_ys_m.append(abs(ex.start_y_m - mid_y))
        summary.zone_counts[ex.pitch_zone.value] += 1
        summary.player_xs[ex.player_id].append(ex.start_x_m)

        if ex.coarse_decision == CoarseDecisionClass.DEFEND:
            summary.off_ball_def_total += 1
            if ex.action_label == BehaviouralActionLabel.PRESS:
                summary.press_count += 1
            continue

        if ex.coarse_decision not in _ON_BALL_CLASSES:
            continue
        cls_val = ex.coarse_decision.value
        summary.on_ball_total += 1
        summary.action_counts[cls_val] += 1
        summary.role_action_counts[role_group_for(ex.canonical_role)][cls_val] += 1
        summary.player_action_counts[ex.player_id][cls_val] += 1
        if ex.action_label == BehaviouralActionLabel.PASS and ex.pass_direction_bin is not None:
            summary.pass_dir_counts[ex.pass_direction_bin.value] += 1
            summary.player_pass_dirs[ex.player_id][ex.pass_direction_bin.value] += 1
        if ex.action_label == BehaviouralActionLabel.PASS and ex.pass_length_bin is not None:
            summary.pass_len_counts[ex.pass_length_bin.value] += 1
        if ex.action_label == BehaviouralActionLabel.SHOOT:
            summary.shot_distances_m.append(
                math.hypot(PITCH_LENGTH_METERS - ex.start_x_m, mid_y - ex.start_y_m)
            )
    return summary


def compute_fidelity_metrics(
    collector: MatchRunCollector,
    player_metrics: Mapping[str, SimulatedPlayerMetrics],
    reference_dataset: BehaviouralDataset,
    *,
    min_player_decisions: int = 3,
) -> BehaviouralFidelityMetrics:
    """Compute multi-dimensional §20.2 behavioural divergence, EMD, and correlations."""
    ref = _summarize_reference_examples(reference_dataset.examples)
    sim_act = Counter[str]()
    sim_pdir = Counter[str]()
    sim_plen = Counter[str]()
    sim_zones = Counter[str]()
    sim_xs: list[float] = []
    sim_abs_ys: list[float] = []
    sim_shot_dists: list[float] = []
    sim_role_actions: dict[str, Counter[str]] = defaultdict(Counter)
    sim_off_ball = 0
    sim_press = 0

    for acc in collector.player_accumulators.values():
        sim_act.update(acc.on_ball_counts)
        sim_pdir.update(acc.pass_dir_counts)
        sim_plen.update(acc.pass_len_counts)
        sim_zones.update(acc.zone_counts)
        sim_xs.extend(acc.xs_m)
        sim_abs_ys.extend(acc.abs_ys_m)
        sim_shot_dists.extend(acc.shot_distances_m)
        sim_off_ball += acc.off_ball_decisions
        sim_press += acc.press_decisions
        group = role_group_for(acc.role)
        sim_role_actions[group].update(acc.on_ball_counts)

    sim_act_dist = _normalize_counter(sim_act)
    ref_act_dist = _normalize_counter(ref.action_counts)
    act_jsd = distribution_jsd(sim_act_dist, ref_act_dist, _ACTION_KEYS) or 0.0
    act_kl = smoothed_kl_divergence(ref_act_dist, sim_act_dist, _ACTION_KEYS)

    sim_tot_onball = sum(sim_act.values())
    sim_dribble_freq = (sim_act["dribble"] / sim_tot_onball) if sim_tot_onball > 0 else None
    ref_dribble_freq = (ref.action_counts["dribble"] / ref.on_ball_total) if ref.on_ball_total > 0 else None
    sim_press_share = (sim_press / sim_off_ball) if sim_off_ball > 0 else None
    ref_press_share = (ref.press_count / ref.off_ball_def_total) if ref.off_ball_def_total > 0 else None

    role_jsd: dict[str, float] = {}
    for group in sorted(set(sim_role_actions.keys()) & set(ref.role_action_counts.keys())):
        jsd = distribution_jsd(
            _normalize_counter(sim_role_actions[group]),
            _normalize_counter(ref.role_action_counts[group]),
            _ACTION_KEYS,
        )
        if jsd is not None:
            role_jsd[group] = jsd

    player_jsds: list[float] = []
    paired_fwd: tuple[list[float], list[float]] = ([], [])
    paired_drib: tuple[list[float], list[float]] = ([], [])
    paired_shoot: tuple[list[float], list[float]] = ([], [])
    paired_x: tuple[list[float], list[float]] = ([], [])

    for sim_p in player_metrics.values():
        ref_id = sim_p.reference_player_id
        if ref_id is None:
            continue
        ref_act_p = ref.player_action_counts.get(ref_id)
        if not ref_act_p:
            continue
        ref_tot_p = sum(ref_act_p.values())
        if sim_p.on_ball_decisions >= min_player_decisions and ref_tot_p >= min_player_decisions:
            p_jsd = distribution_jsd(
                sim_p.on_ball_action_distribution,
                _normalize_counter(ref_act_p),
                _ACTION_KEYS,
            )
            if p_jsd is not None:
                player_jsds.append(p_jsd)
            if sim_p.dribble_frequency is not None:
                paired_drib[0].append(ref_act_p["dribble"] / ref_tot_p)
                paired_drib[1].append(sim_p.dribble_frequency)
            if sim_p.shooting_tendency is not None:
                paired_shoot[0].append(ref_act_p["shoot"] / ref_tot_p)
                paired_shoot[1].append(sim_p.shooting_tendency)
        ref_pdir = ref.player_pass_dirs.get(ref_id)
        if (
            ref_pdir
            and sim_p.forward_pass_rate is not None
            and sum(ref_pdir.values()) >= min_player_decisions
        ):
            paired_fwd[0].append(ref_pdir["forward"] / sum(ref_pdir.values()))
            paired_fwd[1].append(sim_p.forward_pass_rate)
        ref_xs = ref.player_xs.get(ref_id)
        if ref_xs and sim_p.mean_action_x_m is not None:
            paired_x[0].append(sum(ref_xs) / len(ref_xs))
            paired_x[1].append(sim_p.mean_action_x_m)

    correlations = {
        "forward_pass_rate": pearson_correlation(*paired_fwd),
        "dribble_frequency": pearson_correlation(*paired_drib),
        "shooting_tendency": pearson_correlation(*paired_shoot),
        "mean_action_x_m": pearson_correlation(*paired_x),
    }

    return BehaviouralFidelityMetrics(
        sim_on_ball_decisions=sim_tot_onball,
        ref_on_ball_decisions=ref.on_ball_total,
        sim_action_distribution=sim_act_dist,
        ref_action_distribution=ref_act_dist,
        action_distribution_jsd=act_jsd,
        action_distribution_kl=act_kl,
        pass_direction_jsd=distribution_jsd(
            _normalize_counter(sim_pdir), _normalize_counter(ref.pass_dir_counts), _PASS_DIR_KEYS
        ),
        pass_length_jsd=distribution_jsd(
            _normalize_counter(sim_plen), _normalize_counter(ref.pass_len_counts), _PASS_LEN_KEYS
        ),
        zone_jsd=distribution_jsd(
            _normalize_counter(sim_zones), _normalize_counter(ref.zone_counts), _ZONE_KEYS
        ),
        spatial_emd_x_m=earth_movers_distance_1d(sim_xs, ref.xs_m),
        spatial_emd_y_m=earth_movers_distance_1d(sim_abs_ys, ref.abs_ys_m),
        shot_location_emd_m=earth_movers_distance_1d(sim_shot_dists, ref.shot_distances_m),
        dribble_frequency_diff=(
            abs(sim_dribble_freq - ref_dribble_freq)
            if sim_dribble_freq is not None and ref_dribble_freq is not None
            else None
        ),
        pressing_share_diff=(
            abs(sim_press_share - ref_press_share)
            if sim_press_share is not None and ref_press_share is not None
            else None
        ),
        per_player_jsd_mean=(sum(player_jsds) / len(player_jsds)) if player_jsds else None,
        role_action_jsd=role_jsd,
        tendency_correlations=correlations,
    )


def _check_thresholds(
    *,
    shots_mean: float,
    goals_mean: float,
    pass_comp_mean: float,
    illegal_pos: int,
    boundary_viol: int,
    replay_mismatch: int,
    fidelity: BehaviouralFidelityMetrics,
    thresholds: RealismThresholdConfig,
) -> tuple[bool, tuple[str, ...]]:
    failures: list[str] = []
    if thresholds.require_zero_illegal_possession and illegal_pos > 0:
        failures.append(f"illegal_possession_states={illegal_pos}")
    if thresholds.require_zero_boundary_violations and boundary_viol > 0:
        failures.append(f"boundary_violations={boundary_viol}")
    if thresholds.require_zero_replay_mismatches and replay_mismatch > 0:
        failures.append(f"replay_mismatches={replay_mismatch}")
    if not (thresholds.shots_min <= shots_mean <= thresholds.shots_max):
        failures.append(f"shots_mean={shots_mean:.2f}_out_of_range")
    if not (thresholds.goals_min <= goals_mean <= thresholds.goals_max):
        failures.append(f"goals_mean={goals_mean:.2f}_out_of_range")
    if not (thresholds.pass_completion_min <= pass_comp_mean <= thresholds.pass_completion_max):
        failures.append(f"pass_completion_mean={pass_comp_mean:.3f}_out_of_range")
    if fidelity.action_distribution_jsd > thresholds.max_action_jsd:
        failures.append(f"action_jsd={fidelity.action_distribution_jsd:.4f}_exceeds_max")
    return len(failures) == 0, tuple(failures)


def _behaviour_mode_for_variant(variant: PolicyVariant) -> str:
    return {
        PolicyVariant.RULE_BASED: "rule_based",
        PolicyVariant.ROLE_ONLY_UTILITY: "role_default",
        PolicyVariant.STATS_ONLY_UTILITY: "stats_only",
        PolicyVariant.FULL_UTILITY: "stats_plus_event_behaviour",
        PolicyVariant.IMITATION: "imitation_direct",
        PolicyVariant.IMITATION_PRIOR: "imitation_utility_prior",
        PolicyVariant.MAPPO: "mappo_ctde",
    }[variant]


def evaluate_policy_variant(
    variant: PolicyVariant,
    *,
    reference_dataset: BehaviouralDataset,
    conditioning_dataset: BehaviouralDataset | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    imitation_model: ActionImitationNet | None = None,
    mappo_actor: MAPPOActorNet | None = None,
    eval_config: FidelityEvaluationConfig | None = None,
    sim_config: SimulationConfig | None = None,
) -> VariantEvaluationResult:
    """Evaluate a single PolicyVariant across frozen seeds against held-out real behaviour."""
    cfg = eval_config or FidelityEvaluationConfig()
    profile_source = conditioning_dataset if conditioning_dataset is not None else reference_dataset
    collector = run_variant_matches(
        variant,
        eval_config=cfg,
        sim_config=sim_config,
        stat_profiles=stat_profiles,
        reference_dataset=profile_source,
        imitation_model=imitation_model,
        mappo_actor=mappo_actor,
    )
    player_metrics = finalize_player_metrics(collector.player_accumulators)
    fidelity = compute_fidelity_metrics(
        collector,
        player_metrics,
        reference_dataset,
        min_player_decisions=cfg.thresholds.min_player_decisions,
    )
    reports = tuple(collector.reports)
    shots_ci = compute_confidence_interval([r.shots for r in reports])
    goals_ci = compute_confidence_interval([r.goals for r in reports])
    shots90_ci = compute_confidence_interval([r.shots_per90 for r in reports])
    goals90_ci = compute_confidence_interval([r.goals_per90 for r in reports])
    pass_ci = compute_confidence_interval([r.pass_completion_rate for r in reports])
    illegal_pos = sum(r.illegal_possession_states for r in reports)
    boundary_viol = sum(r.boundary_violations for r in reports)
    replay_mis = sum(r.replay_mismatch_count for r in reports)

    passed, failed_checks = _check_thresholds(
        shots_mean=shots_ci.mean,
        goals_mean=goals_ci.mean,
        pass_comp_mean=pass_ci.mean,
        illegal_pos=illegal_pos,
        boundary_viol=boundary_viol,
        replay_mismatch=replay_mis,
        fidelity=fidelity,
        thresholds=cfg.thresholds,
    )
    return VariantEvaluationResult(
        variant=variant,
        behaviour_mode=_behaviour_mode_for_variant(variant),
        seed_reports=reports,
        shots_ci=shots_ci,
        goals_ci=goals_ci,
        shots_per90_ci=shots90_ci,
        goals_per90_ci=goals90_ci,
        pass_completion_ci=pass_ci,
        total_illegal_possession=illegal_pos,
        total_boundary_violations=boundary_viol,
        total_replay_mismatches=replay_mis,
        fidelity=fidelity,
        realism_checks_passed=passed,
        failed_checks=failed_checks,
    )


def compare_policy_variants(
    variants: Sequence[PolicyVariant],
    *,
    reference_dataset: BehaviouralDataset,
    baseline_variant: PolicyVariant = PolicyVariant.ROLE_ONLY_UTILITY,
    conditioning_dataset: BehaviouralDataset | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    imitation_model: ActionImitationNet | None = None,
    mappo_actor: MAPPOActorNet | None = None,
    eval_config: FidelityEvaluationConfig | None = None,
    sim_config: SimulationConfig | None = None,
) -> ComparativeFidelityReport:
    """Compare candidate policies against a role-only baseline under identical frozen seeds (§20.4)."""
    cfg = eval_config or FidelityEvaluationConfig()
    ordered_variants = list(dict.fromkeys([baseline_variant, *variants]))
    results = {
        variant.value: evaluate_policy_variant(
            variant,
            reference_dataset=reference_dataset,
            conditioning_dataset=conditioning_dataset,
            stat_profiles=stat_profiles,
            imitation_model=imitation_model,
            mappo_actor=mappo_actor,
            eval_config=cfg,
            sim_config=sim_config,
        )
        for variant in ordered_variants
    }
    base_res = results[baseline_variant.value]
    improvements = {
        name: float(base_res.fidelity.action_distribution_jsd - res.fidelity.action_distribution_jsd)
        for name, res in results.items()
        if name != baseline_variant.value
    }
    passed_candidates = [
        name
        for name, res in results.items()
        if name != baseline_variant.value
        and res.realism_checks_passed
        and improvements.get(name, 0.0) > 0.0
    ]
    passed_claim = len(passed_candidates) > 0
    if passed_claim and PolicyVariant.MAPPO.value in passed_candidates:
        claim_level = "Level 4/5: Coordinated CTDE MAPPO behaviour within realism bounds and lower divergence than role-only baseline"
    elif passed_claim and any(
        v in passed_candidates for v in (PolicyVariant.IMITATION.value, PolicyVariant.IMITATION_PRIOR.value)
    ):
        claim_level = "Level 3/5: Data-trained behaviour within realism bounds and lower divergence than role-only baseline"
    elif passed_claim:
        claim_level = "Level 2: Profile-conditioned behaviour within realism bounds and lower divergence than role-only baseline"
    else:
        claim_level = "Level 1/2: Simulation runs validly; held-out candidate did not beat role-only baseline within thresholds"

    notes = (
        f"Evaluated {len(cfg.seeds)} seeds x {cfg.max_ticks_per_match} ticks against {len(reference_dataset.match_ids)} held-out match(es).",
        f"Baseline ({baseline_variant.value}) JSD={base_res.fidelity.action_distribution_jsd:.4f}.",
    )
    return ComparativeFidelityReport(
        config=cfg,
        baseline_variant=baseline_variant,
        reference_competition=reference_dataset.competition,
        reference_season=reference_dataset.season,
        reference_match_ids=reference_dataset.match_ids,
        variant_results=results,
        divergence_improvements_over_baseline=improvements,
        passed_fidelity_claim=passed_claim,
        claim_level_supported=claim_level,
        notes=notes,
    )
