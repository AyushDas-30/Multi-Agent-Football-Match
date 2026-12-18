"""CTDE MAPPO baseline training, checkpointing, and hardware benchmark CLI (`python -m training.mappo`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from player_model.profiles.storage import load_player_profiles
from training.imitation.storage import load_imitation_checkpoint
from training.mappo.schemas import ActorConditioningMode, MAPPOConfig, load_mappo_config
from training.mappo.trainer import benchmark_mappo_rollout_and_update, train_mappo


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CTDE MAPPO actor-critic or run hardware rollout+update benchmark (§18, §20)."
    )
    parser.add_argument(
        "--config",
        default="training/configs/mappo_default.yaml",
        help="Path to YAML/JSON MAPPOConfig.",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override total_env_steps.")
    parser.add_argument("--rollout-steps", type=int, default=None, help="Override rollout_steps.")
    parser.add_argument("--epochs", type=int, default=None, help="Override ppo_epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument(
        "--conditioning",
        choices=[m.value for m in ActorConditioningMode],
        default=None,
        help="Override conditioning_mode for §11.4 / E7 ablations.",
    )
    parser.add_argument("--profiles", default="data/profiles/statsbomb_9_281/profiles.json.gz")
    parser.add_argument("--imitation-checkpoint", default="experiments/results/imitation_statsbomb_9_281")
    parser.add_argument("--out-dir", default="experiments/results/mappo_baseline")
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--benchmark-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute MAPPO hardware benchmark or CTDE training run and save artifacts."""
    args = _build_parser().parse_args(argv)
    cfg = load_mappo_config(args.config) if Path(args.config).exists() else MAPPOConfig()
    overrides: dict[str, object] = {}
    if args.steps is not None:
        overrides["total_env_steps"] = args.steps
    if args.rollout_steps is not None:
        overrides["rollout_steps"] = args.rollout_steps
    if args.epochs is not None:
        overrides["ppo_epochs"] = args.epochs
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.conditioning is not None:
        overrides["conditioning_mode"] = ActorConditioningMode(args.conditioning)
    if args.time_budget is not None:
        overrides["time_budget_seconds"] = args.time_budget
    if overrides:
        cfg = cfg.model_copy(update=overrides)

    if args.benchmark_only:
        report = benchmark_mappo_rollout_and_update(
            cfg,
            rollout_steps=cfg.rollout_steps,
            ppo_epochs=min(2, cfg.ppo_epochs),
        )
        print(report.model_dump_json(indent=2))
        return 0

    prof_path = Path(args.profiles)
    stat_profiles = None
    prof_ver = "unconditioned"
    if prof_path.exists():
        cohort = load_player_profiles(prof_path)
        stat_profiles = {p.player_id: p for p in cohort.profiles}
        prof_ver = f"{cohort.competition}:{cohort.season}"

    ckpt_path = Path(args.imitation_checkpoint)
    imitation_model = (
        load_imitation_checkpoint(ckpt_path).model
        if (ckpt_path / "imitation_model.pt").exists()
        else None
    )

    bundle = train_mappo(
        cfg,
        stat_profiles=stat_profiles,
        imitation_model=imitation_model,
        checkpoint_dir=args.out_dir,
        profile_version=prof_ver,
    )
    summary = {
        "out_dir": args.out_dir,
        "model_version": bundle.metadata.model_version,
        "train_updates": bundle.metadata.train_updates,
        "total_env_steps_executed": bundle.metadata.total_env_steps_executed,
        "final_metrics": bundle.metadata.final_metrics.model_dump(),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
