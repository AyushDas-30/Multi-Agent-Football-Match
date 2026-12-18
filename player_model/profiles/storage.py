"""Profile persistence and player lookup helpers separate from raw/processed data (§6.3, §18)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from player_model.profiles.schemas import PlayerProfile, PlayerProfileCohort


def save_player_profiles(
    cohort: PlayerProfileCohort,
    out_dir: str | Path,
) -> Path:
    """Persist derived PlayerProfileCohort and concise inspectable JSON index under data/profiles/."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = target_dir / "profiles.json.gz"
    with gzip.open(cohort_path, "wt", encoding="utf-8") as handle:
        handle.write(cohort.model_dump_json(indent=2))

    index_entries = [
        {
            "player_id": p.player_id,
            "player_name": p.player_name,
            "team_id": p.team_id,
            "team_name": p.team_name,
            "position": p.position,
            "minutes_played": round(p.minutes_played, 2),
            "sample_confidence": round(p.data_quality.sample_confidence, 4),
        }
        for p in cohort.profiles
    ]
    (target_dir / "cohort_index.json").write_text(
        json.dumps(index_entries, indent=2), encoding="utf-8"
    )
    return cohort_path


def load_player_profiles(path: str | Path) -> PlayerProfileCohort:
    """Load validated PlayerProfileCohort from .json or .json.gz."""
    source = Path(path)
    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            raw = handle.read()
    else:
        raw = source.read_text(encoding="utf-8")
    return PlayerProfileCohort.model_validate_json(raw)


def select_player_profile(
    cohort: PlayerProfileCohort,
    player_id: str,
    team_id: str | None = None,
) -> PlayerProfile:
    """Retrieve a specific player's season profile or raise KeyError when absent (§18)."""
    profile = cohort.get_profile(player_id, team_id=team_id)
    if profile is None:
        raise KeyError(f"Player profile not found for player_id={player_id!r}.")
    return profile
