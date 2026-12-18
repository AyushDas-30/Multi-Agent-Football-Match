"""CLI to generate season-specific player profiles and inspect selected players (§18)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import ProfileGenerationConfig
from player_model.profiles.storage import (
    load_player_profiles,
    save_player_profiles,
    select_player_profile,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or inspect season-specific profiles.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz"),
        help="Processed ingested bundle path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/profiles/statsbomb_9_281"),
        help="Target profile storage directory.",
    )
    parser.add_argument(
        "--smoothing-k",
        type=float,
        default=450.0,
        help="Empirical shrinkage smoothing constant k in minutes.",
    )
    parser.add_argument(
        "--inspect",
        type=str,
        default=None,
        help="Optional player_id to inspect as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate cohort profiles from processed dataset or inspect an existing profile."""
    args = _parse_args(argv)
    profiles_file = args.out_dir / "profiles.json.gz"
    if args.inspect is not None and profiles_file.exists():
        cohort = load_player_profiles(profiles_file)
    else:
        bundle = load_ingested_dataset(args.bundle)
        cfg = ProfileGenerationConfig(smoothing_k_minutes=args.smoothing_k)
        cohort = generate_player_profiles(bundle, config=cfg, require_real_data=True)
        save_player_profiles(cohort, args.out_dir)

    if args.inspect is not None:
        selected = select_player_profile(cohort, args.inspect)
        print(selected.model_dump_json(indent=2))
        return 0

    summary = {
        "competition": cohort.competition,
        "season": cohort.season,
        "profile_count": len(cohort.profiles),
        "smoothing_k_minutes": cohort.config.smoothing_k_minutes,
        "output_path": str(args.out_dir / "profiles.json.gz"),
        "sample_players": [
            {
                "player_id": p.player_id,
                "player_name": p.player_name,
                "position": p.position,
                "minutes_played": round(p.minutes_played, 2),
                "sample_confidence": round(p.data_quality.sample_confidence, 4),
            }
            for p in cohort.profiles[:5]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
