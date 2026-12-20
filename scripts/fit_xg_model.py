"""Offline CLI fitting and persisting the versioned logistic xG artifact & model card (Backlog item 5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analytics.xg.model import (
    DEFAULT_XG_ARTIFACT_PATH,
    DEFAULT_XG_MODEL_CARD_PATH,
    LogisticXGModel,
    extract_shot_examples_from_bundle,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit offline xG model and write artifact + model card.")
    parser.add_argument(
        "--bundle",
        default="data/processed/statsbomb_9_281/dataset_bundle.json.gz",
    )
    parser.add_argument("--artifact-out", default=str(DEFAULT_XG_ARTIFACT_PATH))
    parser.add_argument("--model-card-out", default=str(DEFAULT_XG_MODEL_CARD_PATH))
    parser.add_argument("--version", default="logistic_xg_v1")
    parser.add_argument("--l2-penalty", type=float, default=0.5)
    args = parser.parse_args(argv)

    examples, source, seasons, cutoff = extract_shot_examples_from_bundle(Path(args.bundle))
    model = LogisticXGModel.fit(
        examples,
        l2_penalty=args.l2_penalty,
        source=source,
        model_version=args.version,
        training_seasons=seasons,
        data_cutoff=cutoff,
    )
    art_path, card_path = model.save(args.artifact_out, args.model_card_out)
    print(
        json.dumps(
            {
                "artifact_path": str(art_path),
                "model_card_path": str(card_path),
                "model_version": model.metadata.model_version,
                "sample_count": model.metadata.sample_count,
                "brier_score": model.metadata.brier_score,
                "log_loss": model.metadata.log_loss,
                "training_seasons": list(model.metadata.training_seasons),
                "data_cutoff": model.metadata.data_cutoff,
                "artifact_sha256": model.metadata.artifact_sha256,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
