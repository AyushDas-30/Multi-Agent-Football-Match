"""Controlled E1-E8 multi-seed research experiment runner (§20.4, §24.2, §25)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from player_model.behaviour.schemas import BehaviouralDataset
from player_model.behaviour.splits import (
    assert_disjoint_splits,
    split_behaviour_by_matches,
    split_behaviour_by_players,
)
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.profiles.schemas import PlayerProfile
from player_model.profiles.storage import load_player_profiles
from training.evaluation import (
    ComparativeFidelityReport,
    FidelityEvaluationConfig,
    PolicyVariant,
    VariantEvaluationResult,
    compare_policy_variants,
    evaluate_policy_variant,
)
from training.experiments.schemas import (
    ExperimentId,
    ExperimentSuiteConfig,
    ResearchSuiteReport,
    SingleExperimentOutcome,
)
from training.experiments.tracker import log_experiment_run
from training.imitation import (
    ImitationTrainingConfig,
    load_imitation_checkpoint,
    train_imitation_model,
)
from training.imitation.model import ActionImitationNet
from training.mappo import (
    ActorConditioningMode,
    MAPPOConfig,
    train_mappo,
)
from training.mappo.networks import MAPPOActorNet
from training.rewards.schemas import RewardWeightsConfig
from training.rollout.schemas import ControlledTeamsMode, MultiAgentEnvConfig


def _arm_summary(res: VariantEvaluationResult) -> dict[str, Any]:
    reports = res.seed_reports
    compact_mean = sum(r.team_compactness_mean_m for r in reports) / max(1, len(reports))
    poss_mean = sum(r.home_possession_share for r in reports) / max(1, len(reports))
    return {
        "action_jsd": round(float(res.fidelity.action_distribution_jsd), 4),
        "pass_direction_jsd": (
            round(float(res.fidelity.pass_direction_jsd), 4)
            if res.fidelity.pass_direction_jsd is not None
            else None
        ),
        "spatial_emd_x_m": (
            round(float(res.fidelity.spatial_emd_x_m), 2)
            if res.fidelity.spatial_emd_x_m is not None
            else None
        ),
        "per_player_jsd_mean": (
            round(float(res.fidelity.per_player_jsd_mean), 4)
            if res.fidelity.per_player_jsd_mean is not None
            else None
        ),
        "shots_per90_mean": round(float(res.shots_per90_ci.mean), 2),
        "goals_per90_mean": round(float(res.goals_per90_ci.mean), 2),
        "pass_completion_mean": round(float(res.pass_completion_ci.mean), 4),
        "pass_completion_ci95": [
            round(float(res.pass_completion_ci.ci95_low), 4),
            round(float(res.pass_completion_ci.ci95_high), 4),
        ],
        "team_compactness_mean_m": round(float(compact_mean), 2),
        "home_possession_mean": round(float(poss_mean), 4),
        "realism_checks_passed": res.realism_checks_passed,
        "failed_checks": list(res.failed_checks),
        "validity_zero_errors": (
            res.total_illegal_possession + res.total_boundary_violations + res.total_replay_mismatches == 0
        ),
    }


def _train_default_mappo_actor(
    cfg: ExperimentSuiteConfig,
    *,
    mode: ActorConditioningMode = ActorConditioningMode.SHARED_PLAYER,
    reward_weights: RewardWeightsConfig | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    imitation_model: ActionImitationNet | None = None,
    tag: str = "baseline",
) -> tuple[MAPPOActorNet, dict[str, Any]]:
    env_cfg = MultiAgentEnvConfig(
        seed=cfg.seeds[0],
        controlled_teams=ControlledTeamsMode.HOME,
        action_repeat_ticks=4,
        max_ticks=cfg.max_ticks_per_match,
        nominal_half_seconds=cfg.nominal_half_seconds,
        reward_weights=reward_weights or RewardWeightsConfig(),
    )
    mappo_cfg = MAPPOConfig(
        seed=cfg.seeds[0],
        conditioning_mode=mode,
        actor_hidden_dim=64,
        critic_hidden_dim=64,
        total_env_steps=cfg.mappo_train_steps,
        rollout_steps=cfg.mappo_rollout_steps,
        ppo_epochs=cfg.mappo_epochs,
        minibatch_size=max(16, min(64, cfg.mappo_rollout_steps * 5)),
        env_config=env_cfg,
    )
    ckpt_dir = Path(cfg.results_dir) / "experiments_mappo" / tag
    bundle = train_mappo(
        mappo_cfg,
        stat_profiles=stat_profiles,
        imitation_model=imitation_model,
        checkpoint_dir=ckpt_dir,
    )
    fm = bundle.metadata.final_metrics
    train_summary = {
        "updates": bundle.metadata.train_updates,
        "env_steps": bundle.metadata.total_env_steps_executed,
        "policy_loss": round(fm.policy_loss, 5),
        "value_loss": round(fm.value_loss, 5),
        "entropy": round(fm.entropy, 5),
        "mean_step_reward": round(fm.mean_step_reward, 5),
        "mean_return": round(fm.mean_return, 5),
        "checkpoint_dir": str(ckpt_dir),
    }
    return bundle.actor, train_summary


def _slice_e1(matrix: ComparativeFidelityReport) -> SingleExperimentOutcome:
    arms = {
        k: _arm_summary(matrix.variant_results[k])
        for k in ("role_only_utility", "full_utility", "imitation")
        if k in matrix.variant_results
    }
    role_jsd = matrix.variant_results["role_only_utility"].fidelity.action_distribution_jsd
    full_jsd = matrix.variant_results["full_utility"].fidelity.action_distribution_jsd
    im_jsd = (
        matrix.variant_results["imitation"].fidelity.action_distribution_jsd
        if "imitation" in matrix.variant_results
        else None
    )
    best_jsd = min(full_jsd, im_jsd) if im_jsd is not None else full_jsd
    delta = role_jsd - best_jsd
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E1,
        title="Generic vs Player-Conditioned Agents",
        question="Does player identity conditioning improve behavioural fidelity?",
        arms=arms,
        key_metrics={
            "role_only_action_jsd": round(role_jsd, 4),
            "full_utility_action_jsd": round(full_jsd, 4),
            "imitation_action_jsd": round(im_jsd, 4) if im_jsd is not None else None,
            "best_identity_jsd_reduction": round(delta, 4),
        },
        validity_all_passed=all(a["validity_zero_errors"] for a in arms.values()),
        conclusion=(
            f"Player conditioning reduced global action JSD by {delta:+.4f} vs role-only baseline."
            if delta > 0.0
            else "Player conditioning did not lower global action JSD under the tested horizon."
        ),
    )


def _slice_e2(matrix: ComparativeFidelityReport) -> SingleExperimentOutcome:
    arms = {
        k: _arm_summary(matrix.variant_results[k])
        for k in ("rule_based", "full_utility")
        if k in matrix.variant_results
    }
    rule_res = matrix.variant_results["rule_based"]
    util_res = matrix.variant_results["full_utility"]
    delta_jsd = rule_res.fidelity.action_distribution_jsd - util_res.fidelity.action_distribution_jsd
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E2,
        title="Rule-Based vs Utility AI",
        question="Does contextual multi-factor utility decision-making help over heuristics?",
        arms=arms,
        key_metrics={
            "rule_based_action_jsd": round(rule_res.fidelity.action_distribution_jsd, 4),
            "utility_action_jsd": round(util_res.fidelity.action_distribution_jsd, 4),
            "jsd_improvement_over_rule_based": round(delta_jsd, 4),
            "utility_pass_completion": round(util_res.pass_completion_ci.mean, 4),
        },
        validity_all_passed=all(a["validity_zero_errors"] for a in arms.values()),
        conclusion=(
            f"Utility AI lowered action JSD by {delta_jsd:+.4f} vs RuleBasedPolicy."
            if delta_jsd > 0.0
            else f"Utility AI reached JSD={util_res.fidelity.action_distribution_jsd:.4f} vs rule-based={rule_res.fidelity.action_distribution_jsd:.4f}."
        ),
    )


def _slice_e3(
    matrix: ComparativeFidelityReport, mappo_train_info: Mapping[str, Any]
) -> SingleExperimentOutcome:
    arms = {
        k: _arm_summary(matrix.variant_results[k])
        for k in ("full_utility", "mappo")
        if k in matrix.variant_results
    }
    util_res = matrix.variant_results["full_utility"]
    mappo_res = matrix.variant_results["mappo"]
    util_compact = arms["full_utility"]["team_compactness_mean_m"]
    mappo_compact = arms["mappo"]["team_compactness_mean_m"]
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E3,
        title="Utility AI vs CTDE MAPPO",
        question="Does multi-agent RL learning change coordination, tactical stats, and fidelity?",
        arms={**arms, "mappo_training": dict(mappo_train_info)},
        key_metrics={
            "utility_action_jsd": round(util_res.fidelity.action_distribution_jsd, 4),
            "mappo_action_jsd": round(mappo_res.fidelity.action_distribution_jsd, 4),
            "utility_compactness_m": util_compact,
            "mappo_compactness_m": mappo_compact,
            "mappo_shots_per90": round(mappo_res.shots_per90_ci.mean, 2),
        },
        validity_all_passed=all(
            a["validity_zero_errors"] for name, a in arms.items() if "validity_zero_errors" in a
        ),
        conclusion=(
            f"Short-budget MAPPO achieved JSD={mappo_res.fidelity.action_distribution_jsd:.4f}, "
            f"pass_completion={mappo_res.pass_completion_ci.mean:.3f} vs Utility AI JSD="
            f"{util_res.fidelity.action_distribution_jsd:.4f} and pass_completion={util_res.pass_completion_ci.mean:.3f}."
        ),
    )


def _slice_e5(matrix: ComparativeFidelityReport) -> SingleExperimentOutcome:
    arms = {
        k: _arm_summary(matrix.variant_results[k])
        for k in ("stats_only_utility", "full_utility", "imitation")
        if k in matrix.variant_results
    }
    stats_jsd = matrix.variant_results["stats_only_utility"].fidelity.action_distribution_jsd
    full_jsd = matrix.variant_results["full_utility"].fidelity.action_distribution_jsd
    im_jsd = (
        matrix.variant_results["imitation"].fidelity.action_distribution_jsd
        if "imitation" in matrix.variant_results
        else None
    )
    delta_util = stats_jsd - full_jsd
    delta_im = (stats_jsd - im_jsd) if im_jsd is not None else delta_util
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E5,
        title="Statistics-Only vs Statistics + Behavioural Event Data",
        question="Does event-level behavioural data improve player realism beyond season stats?",
        arms=arms,
        key_metrics={
            "stats_only_action_jsd": round(stats_jsd, 4),
            "stats_plus_behaviour_utility_jsd": round(full_jsd, 4),
            "behaviour_imitation_jsd": round(im_jsd, 4) if im_jsd is not None else None,
            "utility_ablation_delta_jsd": round(delta_util, 4),
            "imitation_gain_over_stats_only": round(delta_im, 4),
        },
        validity_all_passed=all(a["validity_zero_errors"] for a in arms.values()),
        conclusion=(
            f"Event-trained behaviour changed action JSD by {delta_im:+.4f} (and conditioned utility by {delta_util:+.4f}) vs stats-only utility."
        ),
    )


def _run_e4(
    cfg: ExperimentSuiteConfig,
    ref_ds: BehaviouralDataset,
    cond_ds: BehaviouralDataset,
    stat_profiles: Mapping[str, PlayerProfile] | None,
) -> SingleExperimentOutcome:
    off_cfg = FidelityEvaluationConfig(
        seeds=cfg.seeds,
        max_ticks_per_match=cfg.max_ticks_per_match,
        nominal_half_seconds=cfg.nominal_half_seconds,
        use_tactical_controllers=False,
        thresholds=cfg.thresholds,
    )
    on_cfg = off_cfg.model_copy(update={"use_tactical_controllers": True})
    res_off = evaluate_policy_variant(
        PolicyVariant.FULL_UTILITY,
        reference_dataset=ref_ds,
        conditioning_dataset=cond_ds,
        stat_profiles=stat_profiles,
        eval_config=off_cfg,
    )
    res_on = evaluate_policy_variant(
        PolicyVariant.FULL_UTILITY,
        reference_dataset=ref_ds,
        conditioning_dataset=cond_ds,
        stat_profiles=stat_profiles,
        eval_config=on_cfg,
    )
    arm_off = _arm_summary(res_off)
    arm_on = _arm_summary(res_on)
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E4,
        title="No Controller vs Team Tactical Controllers",
        question="Does 20-tick team tactical guidance improve compactness, zone fidelity, or passing?",
        arms={"no_controller": arm_off, "with_controller": arm_on},
        key_metrics={
            "compactness_no_controller_m": arm_off["team_compactness_mean_m"],
            "compactness_with_controller_m": arm_on["team_compactness_mean_m"],
            "action_jsd_no_controller": arm_off["action_jsd"],
            "action_jsd_with_controller": arm_on["action_jsd"],
            "pass_completion_delta": round(
                arm_on["pass_completion_mean"] - arm_off["pass_completion_mean"], 4
            ),
        },
        validity_all_passed=arm_off["validity_zero_errors"] and arm_on["validity_zero_errors"],
        conclusion=(
            f"Team controllers changed team compactness from {arm_off['team_compactness_mean_m']:.2f} m to "
            f"{arm_on['team_compactness_mean_m']:.2f} m and action JSD from {arm_off['action_jsd']:.4f} to {arm_on['action_jsd']:.4f}."
        ),
    )


def _run_e6(
    cfg: ExperimentSuiteConfig,
    ref_ds: BehaviouralDataset,
    cond_ds: BehaviouralDataset,
    stat_profiles: Mapping[str, PlayerProfile] | None,
    imitation_model: ActionImitationNet | None,
) -> SingleExperimentOutcome:
    regimes = {
        "fidelity_kl": RewardWeightsConfig(
            team_goal=5.0,
            team_concede=-5.0,
            role_positioning_per_sec=0.40,
            progressive_pass=0.75,
            behaviour_kl_coef=0.50 if imitation_model is not None else 0.0,
        ),
        "performance_goal": RewardWeightsConfig(
            team_goal=15.0,
            team_concede=-15.0,
            high_quality_chance=2.5,
            role_positioning_per_sec=0.05,
            behaviour_kl_coef=0.0,
        ),
    }
    eval_cfg = FidelityEvaluationConfig(
        seeds=cfg.seeds,
        max_ticks_per_match=cfg.max_ticks_per_match,
        nominal_half_seconds=cfg.nominal_half_seconds,
        thresholds=cfg.thresholds,
    )
    arms: dict[str, dict[str, Any]] = {}
    jsds: dict[str, float] = {}
    for name, weights in regimes.items():
        actor, tr_info = _train_default_mappo_actor(
            cfg,
            reward_weights=weights,
            stat_profiles=stat_profiles,
            imitation_model=imitation_model,
            tag=f"e6_{name}",
        )
        ev_res = evaluate_policy_variant(
            PolicyVariant.MAPPO,
            reference_dataset=ref_ds,
            conditioning_dataset=cond_ds,
            stat_profiles=stat_profiles,
            mappo_actor=actor,
            eval_config=eval_cfg,
        )
        arms[name] = {**_arm_summary(ev_res), **tr_info}
        jsds[name] = ev_res.fidelity.action_distribution_jsd

    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E6,
        title="Reward Balance Trade-Off (Fidelity KL vs Performance Goal)",
        question="What is the trade-off between reference KL fidelity shaping and outcome rewards?",
        arms=arms,
        key_metrics={
            "fidelity_kl_action_jsd": round(jsds["fidelity_kl"], 4),
            "performance_goal_action_jsd": round(jsds["performance_goal"], 4),
            "jsd_gap_perf_minus_kl": round(jsds["performance_goal"] - jsds["fidelity_kl"], 4),
            "fidelity_mean_step_reward": arms["fidelity_kl"]["mean_step_reward"],
            "performance_mean_step_reward": arms["performance_goal"]["mean_step_reward"],
        },
        validity_all_passed=all(a["validity_zero_errors"] for a in arms.values()),
        conclusion=(
            f"Fidelity KL regime obtained JSD={jsds['fidelity_kl']:.4f} vs Performance Goal regime JSD={jsds['performance_goal']:.4f}."
        ),
    )


def _run_e7(
    cfg: ExperimentSuiteConfig,
    ref_ds: BehaviouralDataset,
    cond_ds: BehaviouralDataset,
    stat_profiles: Mapping[str, PlayerProfile] | None,
) -> SingleExperimentOutcome:
    eval_cfg = FidelityEvaluationConfig(
        seeds=cfg.seeds,
        max_ticks_per_match=cfg.max_ticks_per_match,
        nominal_half_seconds=cfg.nominal_half_seconds,
        thresholds=cfg.thresholds,
    )
    arms: dict[str, dict[str, Any]] = {}
    role_jsd_means: dict[str, float | None] = {}
    for mode in (
        ActorConditioningMode.SHARED_BASE,
        ActorConditioningMode.SHARED_ROLE,
        ActorConditioningMode.SHARED_PLAYER,
    ):
        actor, tr_info = _train_default_mappo_actor(
            cfg,
            mode=mode,
            stat_profiles=stat_profiles,
            tag=f"e7_{mode.value}",
        )
        ev_res = evaluate_policy_variant(
            PolicyVariant.MAPPO,
            reference_dataset=ref_ds,
            conditioning_dataset=cond_ds,
            stat_profiles=stat_profiles,
            mappo_actor=actor,
            eval_config=eval_cfg,
        )
        arms[mode.value] = {**_arm_summary(ev_res), **tr_info}
        r_vals = list(ev_res.fidelity.role_action_jsd.values())
        role_jsd_means[mode.value] = (sum(r_vals) / len(r_vals)) if r_vals else None

    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E7,
        title="Shared Policy vs Role & Player Conditioning",
        question="Does role/player conditioning improve MAPPO policy differentiation and fidelity?",
        arms=arms,
        key_metrics={
            "shared_base_action_jsd": arms["shared_base"]["action_jsd"],
            "shared_role_action_jsd": arms["shared_role"]["action_jsd"],
            "shared_player_action_jsd": arms["shared_player"]["action_jsd"],
            "shared_role_mean_per_role_jsd": (
                round(role_jsd_means["shared_role"], 4) if role_jsd_means["shared_role"] is not None else None
            ),
        },
        validity_all_passed=all(a["validity_zero_errors"] for a in arms.values()),
        conclusion=(
            f"Tested SHARED_BASE (JSD={arms['shared_base']['action_jsd']:.4f}), SHARED_ROLE "
            f"(JSD={arms['shared_role']['action_jsd']:.4f}), and SHARED_PLAYER (JSD={arms['shared_player']['action_jsd']:.4f})."
        ),
    )


def _run_e8(
    cfg: ExperimentSuiteConfig,
    full_dataset: BehaviouralDataset,
    stat_profiles: Mapping[str, PlayerProfile] | None,
) -> SingleExperimentOutcome:
    import numpy as np

    player_ids = sorted({ex.player_id for ex in full_dataset.examples})
    if len(player_ids) < 3:
        raise ValueError("E8 requires at least 3 distinct players in BehaviouralDataset.")
    perm = list(np.random.default_rng(cfg.seeds[0]).permutation(player_ids))
    n_test = max(1, round(len(perm) * 0.20))
    n_val = max(1, round(len(perm) * 0.15))
    if n_test + n_val >= len(perm):
        n_test = 1
        n_val = 1
    val_pids = [str(p) for p in perm[:n_val]]
    test_pids = [str(p) for p in perm[n_val : n_val + n_test]]

    p_split = split_behaviour_by_players(
        full_dataset, val_player_ids=val_pids, test_player_ids=test_pids
    )
    assert_disjoint_splits(p_split)
    trained = train_imitation_model(
        p_split,
        config=ImitationTrainingConfig(
            epochs=cfg.imitation_epochs,
            batch_size=64,
            seed=cfg.seeds[0],
        ),
        stat_profiles=stat_profiles,
    )
    seen_eval = trained.metadata.train_metrics
    unseen_eval = trained.metadata.test_metrics or trained.metadata.val_metrics

    eval_cfg = FidelityEvaluationConfig(
        seeds=cfg.seeds,
        max_ticks_per_match=cfg.max_ticks_per_match,
        nominal_half_seconds=cfg.nominal_half_seconds,
        thresholds=cfg.thresholds,
    )
    seen_sim = evaluate_policy_variant(
        PolicyVariant.IMITATION,
        reference_dataset=p_split.train,
        conditioning_dataset=p_split.train,
        stat_profiles=stat_profiles,
        imitation_model=trained.model,
        eval_config=eval_cfg,
    )
    unseen_sim = evaluate_policy_variant(
        PolicyVariant.IMITATION,
        reference_dataset=p_split.test,
        conditioning_dataset=p_split.train,
        stat_profiles=stat_profiles,
        imitation_model=trained.model,
        eval_config=eval_cfg,
    )
    nll_gap = unseen_eval.action_nll - seen_eval.action_nll
    return SingleExperimentOutcome(
        experiment_id=ExperimentId.E8,
        title="Seen Players vs Held-Out Unseen Players",
        question="Does the learned player-conditioned model generalize to unseen players?",
        arms={
            "seen_train_players": {
                **_arm_summary(seen_sim),
                "eval_nll": round(seen_eval.action_nll, 4),
                "eval_acc": round(seen_eval.action_accuracy, 4),
                "eval_jsd": round(seen_eval.action_distribution_jsd, 4),
                "player_count": len({ex.player_id for ex in p_split.train.examples}),
            },
            "held_out_unseen_players": {
                **_arm_summary(unseen_sim),
                "eval_nll": round(unseen_eval.action_nll, 4),
                "eval_acc": round(unseen_eval.action_accuracy, 4),
                "eval_jsd": round(unseen_eval.action_distribution_jsd, 4),
                "player_count": len({ex.player_id for ex in p_split.test.examples}),
            },
        },
        key_metrics={
            "seen_nll": round(seen_eval.action_nll, 4),
            "unseen_nll": round(unseen_eval.action_nll, 4),
            "generalization_nll_gap": round(nll_gap, 4),
            "seen_sim_jsd": round(seen_sim.fidelity.action_distribution_jsd, 4),
            "unseen_sim_jsd": round(unseen_sim.fidelity.action_distribution_jsd, 4),
        },
        validity_all_passed=(
            seen_sim.total_illegal_possession + unseen_sim.total_illegal_possession == 0
            and seen_sim.total_replay_mismatches + unseen_sim.total_replay_mismatches == 0
        ),
        conclusion=(
            f"Disjoint unseen-player generalization achieved NLL={unseen_eval.action_nll:.4f} (gap={nll_gap:+.4f} vs seen) "
            f"and simulated unseen JSD={unseen_sim.fidelity.action_distribution_jsd:.4f}."
        ),
    )


def run_experiment_suite(
    cfg: ExperimentSuiteConfig | None = None,
    *,
    dataset: BehaviouralDataset | None = None,
    stat_profiles: Mapping[str, PlayerProfile] | None = None,
    imitation_model: ActionImitationNet | None = None,
    experiment_ids: Sequence[ExperimentId] | None = None,
) -> ResearchSuiteReport:
    """Execute controlled Step 21 experiments E1-E8 with tracking and §25 claim gating."""
    active_cfg = cfg or ExperimentSuiteConfig()
    full_ds = dataset or load_behavioural_dataset(active_cfg.behaviour_dataset_path)
    if stat_profiles is None and Path(active_cfg.profiles_path).exists():
        stat_profiles = {p.player_id: p for p in load_player_profiles(active_cfg.profiles_path).profiles}
    if imitation_model is None and (Path(active_cfg.imitation_ckpt_dir) / "imitation_model.pt").exists():
        imitation_model = load_imitation_checkpoint(active_cfg.imitation_ckpt_dir).model

    if len(full_ds.match_ids) >= 2:
        split = split_behaviour_by_matches(full_ds, test_match_ids=(full_ds.match_ids[-1],))
        cond_ds, ref_ds = split.train, split.test
    else:
        cond_ds, ref_ds = full_ds, full_ds

    requested = set(experiment_ids or tuple(ExperimentId))
    outcomes: dict[str, SingleExperimentOutcome] = {}
    matrix_needed = requested & {ExperimentId.E1, ExperimentId.E2, ExperimentId.E3, ExperimentId.E5}
    highest_claim = "Level 1: Simulator runs validly with deterministic seed controls"

    if matrix_needed:
        variants: list[PolicyVariant] = []
        if ExperimentId.E2 in matrix_needed:
            variants.append(PolicyVariant.RULE_BASED)
        if ExperimentId.E5 in matrix_needed:
            variants.append(PolicyVariant.STATS_ONLY_UTILITY)
        if matrix_needed & {ExperimentId.E1, ExperimentId.E2, ExperimentId.E3, ExperimentId.E5}:
            variants.append(PolicyVariant.FULL_UTILITY)
        if (matrix_needed & {ExperimentId.E1, ExperimentId.E5}) and imitation_model is not None:
            variants.append(PolicyVariant.IMITATION)
        mappo_actor = None
        mappo_info: dict[str, Any] = {}
        if ExperimentId.E3 in matrix_needed:
            mappo_actor, mappo_info = _train_default_mappo_actor(
                active_cfg,
                stat_profiles=stat_profiles,
                imitation_model=imitation_model,
                tag="e3_baseline",
            )
            variants.append(PolicyVariant.MAPPO)

        eval_cfg = FidelityEvaluationConfig(
            seeds=active_cfg.seeds,
            max_ticks_per_match=active_cfg.max_ticks_per_match,
            nominal_half_seconds=active_cfg.nominal_half_seconds,
            thresholds=active_cfg.thresholds,
        )
        matrix = compare_policy_variants(
            variants,
            reference_dataset=ref_ds,
            baseline_variant=PolicyVariant.ROLE_ONLY_UTILITY,
            conditioning_dataset=cond_ds,
            stat_profiles=stat_profiles,
            imitation_model=imitation_model,
            mappo_actor=mappo_actor,
            eval_config=eval_cfg,
        )
        highest_claim = matrix.claim_level_supported
        if ExperimentId.E1 in requested:
            outcomes[ExperimentId.E1.value] = _slice_e1(matrix)
        if ExperimentId.E2 in requested:
            outcomes[ExperimentId.E2.value] = _slice_e2(matrix)
        if ExperimentId.E3 in requested:
            outcomes[ExperimentId.E3.value] = _slice_e3(matrix, mappo_info)
        if ExperimentId.E5 in requested:
            outcomes[ExperimentId.E5.value] = _slice_e5(matrix)

    if ExperimentId.E4 in requested:
        outcomes[ExperimentId.E4.value] = _run_e4(active_cfg, ref_ds, cond_ds, stat_profiles)
    if ExperimentId.E6 in requested:
        outcomes[ExperimentId.E6.value] = _run_e6(
            active_cfg, ref_ds, cond_ds, stat_profiles, imitation_model
        )
    if ExperimentId.E7 in requested:
        outcomes[ExperimentId.E7.value] = _run_e7(active_cfg, ref_ds, cond_ds, stat_profiles)
    if ExperimentId.E8 in requested:
        outcomes[ExperimentId.E8.value] = _run_e8(active_cfg, full_ds, stat_profiles)

    ordered = {eid.value: outcomes[eid.value] for eid in ExperimentId if eid.value in outcomes}
    runs_dir = Path(active_cfg.results_dir) / "runs"
    for exp_id, out in ordered.items():
        log_experiment_run(
            f"experiment_{exp_id.lower()}",
            params={"seeds": list(active_cfg.seeds), "max_ticks": active_cfg.max_ticks_per_match},
            metrics=out.key_metrics,
            output_root=runs_dir,
        )

    return ResearchSuiteReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        dataset_competition=full_ds.competition,
        dataset_season=full_ds.season,
        reference_match_ids=ref_ds.match_ids,
        seeds=active_cfg.seeds,
        thresholds=active_cfg.thresholds,
        experiments=ordered,
        highest_verified_claim_level=highest_claim,
    )
