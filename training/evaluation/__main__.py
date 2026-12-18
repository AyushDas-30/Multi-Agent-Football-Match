"""CLI for multi-seed held-out behavioural fidelity comparison (`python -m training.evaluation`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from player_model.behaviour.splits import split_behaviour_by_matches
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.profiles.storage import load_player_profiles
from training.evaluation.evaluator import compare_policy_variants
from training.evaluation.schemas import FidelityEvaluationConfig, PolicyVariant
from training.imitation.storage import load_imitation_checkpoint
from training.mappo.storage import load_mappo_actor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-seed simulation realism and behavioural fidelity (§20)."
    )
    parser.add_argument(
        "--behaviour-dataset",
        default="data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz",
        help="Path to Step 16 BehaviouralDataset (.json.gz).",
    )
    parser.add_argument(
        "--profiles",
        default="data/profiles/statsbomb_9_281/profiles.json.gz",
        help="Optional path to Step 14 PlayerProfileCohort (.json.gz).",
    )
    parser.add_argument(
        "--checkpoint",
        default="experiments/results/imitation_statsbomb_9_281",
        help="Optional trained imitation checkpoint directory.",
    )
    parser.add_argument(
        "--mappo-checkpoint",
        default="experiments/results/mappo_baseline",
        help="Optional trained Step 20 MAPPO checkpoint directory.",
    )
    parser.add_argument(
        "--out-file",
        default="experiments/results/evaluation_statsbomb_9_281/fidelity_report.json",
        help="Path for JSON ComparativeFidelityReport output.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--max-ticks", type=int, default=1200)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate role-only baseline vs profile & imitation policies on held-out matches."""
    args = _build_parser().parse_args(argv)
    dataset = load_behavioural_dataset(args.behaviour_dataset)
    if len(dataset.match_ids) >= 2:
        split = split_behaviour_by_matches(dataset, test_match_ids=(dataset.match_ids[-1],))
        cond_ds, ref_ds = split.train, split.test
    else:
        cond_ds, ref_ds = dataset, dataset

    prof_path = Path(args.profiles)
    stat_profiles = (
        {p.player_id: p for p in load_player_profiles(prof_path).profiles}
        if prof_path.exists()
        else None
    )

    ckpt_path = Path(args.checkpoint)
    imitation_model = None
    variants = [PolicyVariant.STATS_ONLY_UTILITY, PolicyVariant.FULL_UTILITY]
    if (ckpt_path / "imitation_model.pt").exists():
        imitation_model = load_imitation_checkpoint(ckpt_path).model
        variants.extend([PolicyVariant.IMITATION, PolicyVariant.IMITATION_PRIOR])

    mappo_path = Path(args.mappo_checkpoint)
    mappo_actor = None
    if (mappo_path / "mappo_actor.pt").exists():
        mappo_actor, _ = load_mappo_actor(mappo_path)
        variants.append(PolicyVariant.MAPPO)

    eval_cfg = FidelityEvaluationConfig(
        seeds=tuple(args.seeds),
        max_ticks_per_match=args.max_ticks,
    )
    report = compare_policy_variants(
        variants,
        reference_dataset=ref_ds,
        baseline_variant=PolicyVariant.ROLE_ONLY_UTILITY,
        conditioning_dataset=cond_ds,
        stat_profiles=stat_profiles,
        imitation_model=imitation_model,
        mappo_actor=mappo_actor,
        eval_config=eval_cfg,
    )
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    concise = {
        "out_file": str(out_path),
        "reference_match_ids": list(report.reference_match_ids),
        "passed_fidelity_claim": report.passed_fidelity_claim,
        "claim_level_supported": report.claim_level_supported,
        "variants": {
            k: {
                "action_jsd": round(v.fidelity.action_distribution_jsd, 4),
                "pass_dir_jsd": (
                    round(v.fidelity.pass_direction_jsd, 4)
                    if v.fidelity.pass_direction_jsd is not None
                    else None
                ),
                "spatial_emd_x_m": (
                    round(v.fidelity.spatial_emd_x_m, 2)
                    if v.fidelity.spatial_emd_x_m is not None
                    else None
                ),
                "shots_per90_mean": round(v.shots_per90_ci.mean, 2),
                "pass_completion_mean": round(v.pass_completion_ci.mean, 3),
                "realism_passed": v.realism_checks_passed,
                "failed_checks": list(v.failed_checks),
            }
            for k, v in report.variant_results.items()
        },
        "improvements_vs_baseline": {
            k: round(v, 4) for k, v in report.divergence_improvements_over_baseline.items()
        },
    }
    print(json.dumps(concise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
