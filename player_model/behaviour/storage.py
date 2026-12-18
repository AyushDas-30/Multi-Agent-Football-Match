"""Versioned storage, optional Parquet export, and lookup for behavioural datasets (§16)."""

from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

from player_model.behaviour.schemas import BehaviouralDataset, PlayerBehaviouralProfile


def _write_summary(dataset: BehaviouralDataset, summary_path: Path) -> None:
    action_counts = dict(sorted(Counter(ex.action_label.value for ex in dataset.examples).items()))
    summary = {
        "competition": dataset.competition,
        "season": dataset.season,
        "transformation_version": dataset.transformation_version,
        "match_ids": list(dataset.match_ids),
        "example_count": len(dataset.examples),
        "player_count": len(dataset.player_profiles),
        "action_counts": action_counts,
        "is_synthetic_test_fixture": dataset.source_references.is_synthetic_test_fixture,
        "players": {
            prof.player_id: {
                "player_name": prof.player_name,
                "team_id": prof.team_id,
                "role": prof.canonical_role.value,
                "decision_count": prof.decision_count,
                "on_ball_count": prof.on_ball_count,
                "preferred_attacking_zones": [z.value for z in prof.preferred_attacking_zones],
            }
            for prof in dataset.player_profiles
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def export_examples_parquet(dataset: BehaviouralDataset, parquet_path: str | Path) -> Path:
    """Export contextual behavioural examples to a tabular Parquet file (§16)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet export requires pyarrow to be installed.") from exc

    target = Path(parquet_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [ex.model_dump(mode="json") for ex in dataset.examples]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, target)
    return target


def save_behavioural_dataset(
    dataset: BehaviouralDataset,
    output_dir: str | Path,
    *,
    export_parquet: bool = False,
) -> Path:
    """Persist BehaviouralDataset separately from raw data and season stats (§2.6, §2.7)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_path = out / "behaviour_dataset.json.gz"
    with gzip.open(dataset_path, "wt", encoding="utf-8") as handle:
        handle.write(dataset.model_dump_json(indent=2))
    _write_summary(dataset, out / "behaviour_summary.json")
    if export_parquet and dataset.examples:
        export_examples_parquet(dataset, out / "behaviour_examples.parquet")
    return dataset_path


def load_behavioural_dataset(path: str | Path) -> BehaviouralDataset:
    """Load and validate a persisted BehaviouralDataset from .json.gz, .json, or directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "behaviour_dataset.json.gz"
    if target.suffix == ".gz":
        with gzip.open(target, "rt", encoding="utf-8") as handle:
            raw = handle.read()
    else:
        raw = target.read_text(encoding="utf-8")
    return BehaviouralDataset.model_validate_json(raw)


def select_player_behaviour(
    dataset: BehaviouralDataset,
    player_id: str,
    team_id: str | None = None,
) -> PlayerBehaviouralProfile:
    """Retrieve a player's behavioural fingerprint or raise KeyError when missing."""
    found = dataset.get_player_behaviour(player_id, team_id=team_id)
    if found is None:
        raise KeyError(f"Player {player_id!r} not found in behavioural dataset.")
    return found
