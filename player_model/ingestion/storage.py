"""Transformed dataset storage and loading separate from immutable raw files (§6.3)."""

from __future__ import annotations

import gzip
from pathlib import Path

from player_model.ingestion.schemas import IngestedDatasetBundle
from player_model.validation.coverage import DatasetValidationReport


def save_ingested_dataset(
    bundle: IngestedDatasetBundle,
    report: DatasetValidationReport,
    out_dir: str | Path,
) -> Path:
    """Persist validated transformed dataset, report, and provenance into processed storage."""
    if not report.valid:
        joined = "; ".join(report.errors)
        raise ValueError(f"Cannot store invalid ingested dataset: {joined}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = target_dir / "dataset_bundle.json.gz"
    with gzip.open(bundle_path, "wt", encoding="utf-8") as handle:
        handle.write(bundle.model_dump_json(indent=2))
    (target_dir / "provenance.json").write_text(
        bundle.provenance.model_dump_json(indent=2), encoding="utf-8"
    )
    (target_dir / "validation_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return bundle_path


def load_ingested_dataset(path: str | Path) -> IngestedDatasetBundle:
    """Load and validate an IngestedDatasetBundle from .json or .json.gz."""
    source = Path(path)
    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            raw = handle.read()
    else:
        raw = source.read_text(encoding="utf-8")
    return IngestedDatasetBundle.model_validate_json(raw)
