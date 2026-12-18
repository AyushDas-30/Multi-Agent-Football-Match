"""CLI to build, export, and inspect player behavioural event datasets (`python -m player_model.behaviour`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from player_model.behaviour.extractor import build_behavioural_dataset
from player_model.behaviour.storage import (
    load_behavioural_dataset,
    save_behavioural_dataset,
    select_player_behaviour,
)
from player_model.ingestion.storage import load_ingested_dataset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract, persist, and inspect contextual behavioural event datasets (§7.4, §11.3)."
    )
    parser.add_argument(
        "--bundle",
        default="data/processed/statsbomb_9_281/dataset_bundle.json.gz",
        help="Path to ingested processed dataset bundle (.json.gz).",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/behaviour/statsbomb_9_281",
        help="Directory for persisted behavioural dataset outputs.",
    )
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Also export contextual examples to behaviour_examples.parquet.",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic test-only bundles during generation.",
    )
    parser.add_argument(
        "--inspect",
        default=None,
        help="Player ID to inspect from saved behavioural dataset.",
    )
    return parser


def _inspect_player(dataset_dir: Path, player_id: str) -> None:
    dataset = load_behavioural_dataset(dataset_dir)
    prof = select_player_behaviour(dataset, player_id)
    summary = {
        "player_id": prof.player_id,
        "player_name": prof.player_name,
        "role": prof.canonical_role.value,
        "decision_count": prof.decision_count,
        "on_ball_action_distribution": prof.on_ball_action_distribution,
        "pass_direction_distribution": prof.pass_direction_distribution,
        "pass_length_distribution": prof.pass_length_distribution,
        "preferred_attacking_zones": [z.value for z in prof.preferred_attacking_zones],
        "normalized_tendencies": prof.normalized_tendencies,
        "data_quality_notes": prof.data_quality_notes,
    }
    print(json.dumps(summary, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    """Build behavioural event datasets from ingested bundles and optionally inspect a player."""
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    dataset_file = out_dir / "behaviour_dataset.json.gz"
    if args.inspect is not None and dataset_file.exists():
        _inspect_player(out_dir, args.inspect)
        return 0

    bundle = load_ingested_dataset(args.bundle)
    dataset = build_behavioural_dataset(bundle, require_real_data=not args.allow_synthetic)
    saved = save_behavioural_dataset(dataset, out_dir, export_parquet=args.parquet)
    print(
        f"Saved {len(dataset.examples)} contextual examples and {len(dataset.player_profiles)} "
        f"player behavioural profiles to {saved}"
    )
    if args.inspect is not None:
        _inspect_player(out_dir, args.inspect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
