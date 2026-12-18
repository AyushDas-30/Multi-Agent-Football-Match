"""Hermetic tests for Step 13 real player data ingestion, validation, and provenance (§6)."""

from __future__ import annotations

import json
from pathlib import Path

from player_model.ingestion.schemas import DataProvenance
from player_model.ingestion.statsbomb import (
    StatsBombOpenDataProvider,
    statsbomb_coords_to_pitch_m,
)
from player_model.ingestion.storage import load_ingested_dataset, save_ingested_dataset
from player_model.validation.coverage import validate_ingested_dataset
from simulation.player_state import PlayerRole


def _build_lineup_team(team_id: int, team_name: str, id_offset: int) -> dict:
    positions = [
        ("Goalkeeper", 1),
        ("Right Back", 2),
        ("Right Center Back", 4),
        ("Left Center Back", 5),
        ("Left Back", 3),
        ("Center Defensive Midfield", 6),
        ("Right Center Midfield", 8),
        ("Left Center Midfield", 10),
        ("Right Wing", 7),
        ("Left Wing", 11),
        ("Center Forward", 9),
    ]
    lineup = [
        {
            "player_id": id_offset + idx,
            "player_name": f"{team_name} Player {idx}",
            "jersey_number": shirt,
            "cards": [],
            "positions": [
                {
                    "position": pos_name,
                    "from": "00:00",
                    "to": None,
                    "from_period": 1,
                    "to_period": 2,
                    "start_reason": "Starting XI",
                }
            ],
        }
        for idx, (pos_name, shirt) in enumerate(positions)
    ]
    return {"team_id": team_id, "team_name": team_name, "lineup": lineup}


def _write_minimal_statsbomb_fixture(raw_dir: Path, *, include_away_gk: bool = True) -> None:
    (raw_dir / "matches" / "9").mkdir(parents=True, exist_ok=True)
    (raw_dir / "lineups").mkdir(parents=True, exist_ok=True)
    (raw_dir / "events").mkdir(parents=True, exist_ok=True)

    matches = [
        {
            "match_id": 9001,
            "competition": {"competition_id": 9, "competition_name": "Test League"},
            "season": {"season_id": 281, "season_name": "2023/2024"},
            "home_team": {"home_team_id": 100, "home_team_name": "Home FC"},
            "away_team": {"away_team_id": 200, "away_team_name": "Away FC"},
        }
    ]
    (raw_dir / "matches" / "9" / "281.json").write_text(
        json.dumps(matches), encoding="utf-8"
    )

    home_team = _build_lineup_team(100, "Home FC", 1000)
    away_team = _build_lineup_team(200, "Away FC", 2000)
    if not include_away_gk:
        away_team["lineup"][0]["positions"][0]["position"] = "Center Midfield"
    (raw_dir / "lineups" / "9001.json").write_text(
        json.dumps([home_team, away_team]), encoding="utf-8"
    )

    events = [
        {
            "id": "ev_pass_1",
            "period": 1,
            "minute": 10,
            "second": 15,
            "type": {"name": "Pass"},
            "team": {"id": 100, "name": "Home FC"},
            "player": {"id": 1010, "name": "Home FC Player 10"},
            "location": [60.0, 40.0],
            "under_pressure": False,
            "pass": {
                "end_location": [90.0, 40.0],
                "height": {"name": "Ground Pass"},
                "body_part": {"name": "Right Foot"},
                "shot_assist": True,
                "goal_assist": True,
            },
        },
        {
            "id": "ev_shot_1",
            "period": 1,
            "minute": 10,
            "second": 18,
            "type": {"name": "Shot"},
            "team": {"id": 100, "name": "Home FC"},
            "player": {"id": 1008, "name": "Home FC Player 8"},
            "location": [96.0, 40.0],
            "under_pressure": True,
            "shot": {
                "end_location": [120.0, 40.0, 1.0],
                "statsbomb_xg": 0.42,
                "outcome": {"name": "Goal"},
                "body_part": {"name": "Right Foot"},
            },
        },
        {
            "id": "ev_half1_end",
            "period": 1,
            "minute": 46,
            "second": 0,
            "type": {"name": "Half End"},
        },
        {
            "id": "ev_half2_end",
            "period": 2,
            "minute": 92,
            "second": 0,
            "type": {"name": "Half End"},
        },
    ]
    (raw_dir / "events" / "9001.json").write_text(json.dumps(events), encoding="utf-8")


def test_statsbomb_coords_transform_maps_to_cartesian_bottom_left_meters() -> None:
    top_left = statsbomb_coords_to_pitch_m([0.0, 0.0])
    bottom_right = statsbomb_coords_to_pitch_m([120.0, 80.0])
    center = statsbomb_coords_to_pitch_m([60.0, 40.0])

    assert top_left == (0.0, 68.0)
    assert bottom_right == (105.0, 0.0)
    assert center == (52.5, 34.0)


def test_statsbomb_provider_validates_two_xi_with_gk_and_stores_separately(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    _write_minimal_statsbomb_fixture(raw_dir, include_away_gk=True)

    provider = StatsBombOpenDataProvider(raw_dir)
    bundle = provider.load_dataset(9, 281)
    assert len(bundle.matches) == 1
    assert len(bundle.identities) == 22

    # Mark synthetic test fixture explicitly per §6.2; rejected in strict mode, accepted when flagged.
    labeled = bundle.model_copy(
        update={
            "provenance": bundle.provenance.model_copy(update={"is_synthetic_test_fixture": True})
        }
    )
    strict_report = validate_ingested_dataset(labeled, require_real_data=True)
    assert strict_report.valid is False
    assert any("Synthetic test fixtures" in err for err in strict_report.errors)

    fixture_report = validate_ingested_dataset(labeled, require_real_data=False)
    assert fixture_report.valid is True
    assert fixture_report.players_validated == 22

    passer_stat = next(s for s in bundle.season_stats if s.player_id == "1010")
    shooter_stat = next(s for s in bundle.season_stats if s.player_id == "1008")
    assert passer_stat.passes_attempted == 1
    assert passer_stat.passes_completed == 1
    assert passer_stat.progressive_passes == 1
    assert passer_stat.key_passes == 1
    assert passer_stat.assists == 1
    assert passer_stat.xa is None
    assert shooter_stat.goals == 1
    assert shooter_stat.shots_on_target == 1
    assert shooter_stat.xg == 0.42
    assert shooter_stat.minutes_played == 92.0

    saved_path = save_ingested_dataset(bundle, validate_ingested_dataset(bundle), out_dir)
    reloaded = load_ingested_dataset(saved_path)
    assert reloaded == bundle
    assert (out_dir / "provenance.json").exists()
    assert (out_dir / "validation_report.json").exists()


def test_validate_ingested_dataset_rejects_missing_gk_or_incomplete_xi(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_bad"
    _write_minimal_statsbomb_fixture(raw_dir, include_away_gk=False)
    bundle = StatsBombOpenDataProvider(raw_dir).load_dataset(9, 281)

    report = validate_ingested_dataset(bundle, require_real_data=True)
    assert report.valid is False
    assert any("missing a designated GK" in err for err in report.errors)

    # Confirm realBundesliga 9/281 processed dataset generated into data/processed is valid if present.
    real_processed = Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")
    if real_processed.exists():
        real_bundle = load_ingested_dataset(real_processed)
        assert isinstance(real_bundle.provenance, DataProvenance)
        assert real_bundle.provenance.is_synthetic_test_fixture is False
        assert validate_ingested_dataset(real_bundle, require_real_data=True).valid is True
        assert any(i.canonical_role == PlayerRole.GK for i in real_bundle.identities)
