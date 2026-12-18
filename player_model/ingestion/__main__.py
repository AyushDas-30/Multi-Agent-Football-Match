"""CLI entrypoint for fetching, validating, and storing real player data (§6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from player_model.ingestion.statsbomb import (
    StatsBombOpenDataProvider,
    fetch_statsbomb_open_data,
)
from player_model.ingestion.storage import save_ingested_dataset
from player_model.validation.coverage import validate_ingested_dataset


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest real football player data.")
    parser.add_argument("--competition-id", type=int, default=9, help="StatsBomb competition ID.")
    parser.add_argument("--season-id", type=int, default=281, help="StatsBomb season ID.")
    parser.add_argument("--max-matches", type=int, default=2, help="Match limit to fetch/parse.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/statsbomb"),
        help="Immutable raw directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/statsbomb_9_281"),
        help="Derived output directory.",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing immutable raw files before transforming.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Ingest, validate coverage/provenance, and persist transformed bundle."""
    args = _parse_args(argv)
    if args.fetch:
        fetch_statsbomb_open_data(
            competition_id=args.competition_id,
            season_id=args.season_id,
            raw_dir=args.raw_dir,
            max_matches=args.max_matches,
        )
    provider = StatsBombOpenDataProvider(args.raw_dir)
    bundle = provider.load_dataset(
        args.competition_id, args.season_id, max_matches=args.max_matches
    )
    report = validate_ingested_dataset(bundle, require_real_data=True)
    if not report.valid:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 1
    out_bundle = save_ingested_dataset(bundle, report, args.out_dir)
    payload = {
        "provenance": bundle.provenance.model_dump(mode="json"),
        "validation_report": report.model_dump(mode="json"),
        "output_bundle": str(out_bundle),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
