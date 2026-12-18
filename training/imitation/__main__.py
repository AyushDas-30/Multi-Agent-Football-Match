"""CLI to train, evaluate, and save a player-conditioned imitation policy (`python -m training.imitation`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from player_model.behaviour.splits import (
    BehaviouralSplitResult,
    assert_disjoint_splits,
    split_behaviour_by_matches,
    split_behaviour_temporal,
)
from player_model.behaviour.storage import load_behavioural_dataset
from player_model.profiles.storage import load_player_profiles
from training.imitation.schemas import ImitationTrainingConfig
from training.imitation.storage import save_imitation_checkpoint
from training.imitation.trainer import train_imitation_model


def build_default_imitation_split(dataset) -> BehaviouralSplitResult:
    """Build leakage-free train/val/test split holding out the latest match when possible."""
    mids = dataset.match_ids
    if len(mids) >= 3:
        return split_behaviour_by_matches(
            dataset, val_match_ids=(mids[-2],), test_match_ids=(mids[-1],)
        )
    if len(mids) == 2:
        match_holdout = split_behaviour_by_matches(dataset, test_match_ids=(mids[-1],))
        inner = split_behaviour_temporal(
            match_holdout.train, train_fraction=0.85, val_fraction=0.0
        )
        split = BehaviouralSplitResult(
            split_strategy="match+temporal_val",
            train=inner.train,
            validation=inner.test,
            test=match_holdout.test,
        )
        assert_disjoint_splits(split)
        return split
    return split_behaviour_temporal(dataset, train_fraction=0.70, val_fraction=0.15)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a player-conditioned action imitation model (§11.3, §18)."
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
        "--out-dir",
        default="experiments/results/imitation_statsbomb_9_281",
        help="Output checkpoint and model card directory.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run deterministic imitation training on historical event data splits."""
    args = _build_parser().parse_args(argv)
    dataset = load_behavioural_dataset(args.behaviour_dataset)
    profiles_path = Path(args.profiles)
    stat_profiles = (
        {p.player_id: p for p in load_player_profiles(profiles_path).profiles}
        if profiles_path.exists()
        else None
    )
    split = build_default_imitation_split(dataset)
    cfg = ImitationTrainingConfig(
        epochs=args.epochs,
        seed=args.seed,
        include_behaviour_conditioning=not args.stats_only,
    )
    trained = train_imitation_model(split, config=cfg, stat_profiles=stat_profiles)
    ckpt = save_imitation_checkpoint(trained, args.out_dir)
    tm = trained.metadata.test_metrics or trained.metadata.val_metrics
    summary = {
        "checkpoint": str(ckpt),
        "best_epoch": trained.metadata.best_epoch,
        "behaviour_mode": trained.metadata.behaviour_mode,
        "eval_samples": tm.sample_count,
        "action_accuracy": round(tm.action_accuracy, 4),
        "action_nll": round(tm.action_nll, 4),
        "action_ece": round(tm.action_ece, 4),
        "action_distribution_jsd": round(tm.action_distribution_jsd, 4),
        "empirical_action_distribution": tm.empirical_action_distribution,
        "predicted_action_distribution": tm.predicted_action_distribution,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
