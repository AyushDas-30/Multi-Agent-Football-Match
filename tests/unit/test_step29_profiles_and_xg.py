"""Unit and integration tests for Step 29 player evidence blending and Backlog item 5 xG artifact."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from analytics.xg.model import (
    DEFAULT_XG_ARTIFACT_PATH,
    DEFAULT_XG_MODEL_CARD_PATH,
    LogisticXGModel,
    extract_shot_features,
    load_or_fit_default_xg_model,
)
from backend.main import create_app
from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.coordinates import Position2D
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole


def _make_profile(
    player_id: str,
    player_name: str,
    *,
    team_id: str = "bay",
    season: str = "2026/27",
    minutes: float,
    role: PlayerRole = PlayerRole.CM,
    tech_score: float = 0.80,
    def_score: float = 0.70,
    beh_score: float = 0.65,
) -> PlayerProfile:
    prov = DataProvenance(
        provider="statsbomb",
        source_url_or_id=f"test:{season}",
        retrieval_date="2026-12-19",
        competition="Bundesliga",
        season=season,
        data_version="1.0",
        license_reference="test-fixture",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id=player_id,
        team_id=team_id,
        competition="Bundesliga",
        season=season,
        minutes_played=minutes,
        appearances=max(1, int(round(minutes / 90.0))),
        starts=max(0, int(minutes // 90)),
    )
    feat = PlayerFeatureRow(
        player_id=player_id,
        team_id=team_id,
        competition="Bundesliga",
        season=season,
        minutes_played=minutes,
        appearances=raw.appearances,
    )
    quality = ProfileDataQuality(
        sample_confidence=min(1.0, minutes / (minutes + 450.0)),
        minutes_played=minutes,
        smoothing_k_minutes=450.0,
        is_synthetic_test_fixture=True,
    )
    return PlayerProfile(
        player_id=player_id,
        player_name=player_name,
        team_id=team_id,
        team_name="FC Bayern",
        season=season,
        competition="Bundesliga",
        position=role.value.upper(),
        canonical_role=role,
        primary_position=role.value.upper(),
        minutes_played=minutes,
        raw_statistics=raw,
        feature_row=feat,
        technical={"passing": tech_score, "playmaking": tech_score, "tackling": def_score, "interception": def_score},
        physical={"stamina_proxy": 0.72},
        tactical={"defensive_awareness": def_score, "pressing_tendency": def_score, "progression_involvement": tech_score},
        behaviour={"ball_retention_tendency": beh_score, "forward_pass_tendency": beh_score},
        attributes={"passing": tech_score},
        role_policy_defaults={"pace": 0.68, "stamina": 0.80},
        data_quality=quality,
        source_references=prov,
    )


def test_regular_starter_new_signing_debutant_and_gk_evidence() -> None:
    cfg = ProfileGenerationConfig(smoothing_k_minutes=450.0, historical_decay=0.65, positional_prior_score=0.50)

    starter = build_profile_with_evidence(
        _make_profile("p_starter", "Regular Starter", minutes=1800.0, tech_score=0.85, def_score=0.75, beh_score=0.70),
        config=cfg,
    )
    assert set(starter.rating_evidence.keys()) == {
        "physical",
        "technical",
        "defensive",
        "mental",
        "goalkeeping",
        "behavioural",
    }
    assert starter.rating_evidence["technical"].source == "observed"
    assert starter.rating_evidence["technical"].is_estimate is False
    assert starter.rating_evidence["technical"].confidence == pytest.approx(0.80)
    assert starter.rating_evidence["physical"].is_estimate is True
    assert starter.is_estimated_profile is False

    history = _make_profile(
        "p_signing", "New Signing", team_id="prev_club", season="2025/26", minutes=1800.0, tech_score=0.90, def_score=0.60, beh_score=0.80
    )
    signing = build_profile_with_evidence(
        _make_profile("p_signing", "New Signing", minutes=180.0, tech_score=0.40, def_score=0.60, beh_score=0.60),
        historical_profiles=[history],
        config=cfg,
    )
    tech_sig = signing.rating_evidence["technical"]
    assert tech_sig.source == "historical_blend"
    assert tech_sig.is_estimate is True
    assert tech_sig.historical_weight > tech_sig.current_weight
    assert 0.55 < (tech_sig.rating or 0.0) < 0.85

    debutant = build_profile_with_evidence(
        _make_profile("p_debut", "Academy Debutant", minutes=45.0, tech_score=0.95, def_score=0.95, beh_score=0.95),
        config=cfg,
    )
    tech_deb = debutant.rating_evidence["technical"]
    assert tech_deb.source == "positional_prior"
    assert tech_deb.is_estimate is True
    assert tech_deb.confidence < 0.15
    assert tech_deb.prior_weight > 0.80
    assert (tech_deb.rating or 0.0) < 0.60
    assert signing.rating_evidence["technical"].confidence > tech_deb.confidence
    assert debutant.is_estimated_profile is True

    gk = build_profile_with_evidence(
        _make_profile("p_gk", "Keeper", minutes=900.0, role=PlayerRole.GK),
        config=cfg,
    )
    assert gk.rating_evidence["goalkeeping"].is_estimate is True
    assert "no_gk_psxg_save_feed" in gk.rating_evidence["goalkeeping"].notes


def test_api_player_detail_exposes_rating_evidence_and_estimate_flag(tmp_path: Path) -> None:
    deb = build_profile_with_evidence(
        _make_profile("p_deb", "Debutant", minutes=45.0, tech_score=0.80)
    )
    cohort = PlayerProfileCohort(
        competition="Bundesliga",
        season="2026/27",
        config=ProfileGenerationConfig(),
        source_references=deb.source_references,
        profiles=(deb,),
    )
    save_player_profiles(cohort, tmp_path / "profiles" / "bundesliga_2026_27")

    with TestClient(create_app(data_dir=tmp_path)) as client:
        resp = client.get("/players/p_deb")
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_estimated_profile"] is True
        assert set(body["rating_evidence"].keys()) == {
            "physical",
            "technical",
            "defensive",
            "mental",
            "goalkeeping",
            "behavioural",
        }
        assert body["rating_evidence"]["technical"]["is_estimate"] is True


def test_offline_xg_artifact_model_card_and_fresh_process_reproducibility() -> None:
    assert DEFAULT_XG_ARTIFACT_PATH.is_file()
    assert DEFAULT_XG_MODEL_CARD_PATH.is_file()

    card_text = DEFAULT_XG_MODEL_CARD_PATH.read_text(encoding="utf-8")
    for heading in ("Training seasons", "Data cutoff", "Feature Definitions", "Brier score", "Log loss", "Reliability Calibration Bins"):
        assert heading in card_text

    loaded = load_or_fit_default_xg_model(artifact_path=DEFAULT_XG_ARTIFACT_PATH)
    assert loaded.metadata.artifact_sha256 is not None
    assert loaded.metadata.sample_count > 0
    assert loaded.metadata.training_seasons
    assert loaded.metadata.data_cutoff

    pitch = Pitch()
    shots = [
        extract_shot_features(Position2D(x=99.0, y=34.0), True, pitch),
        extract_shot_features(Position2D(x=94.0, y=34.0), True, pitch, shot_type="penalty"),
        extract_shot_features(Position2D(x=96.0, y=32.0), True, pitch, body_part="head", under_pressure=True),
        extract_shot_features(Position2D(x=78.0, y=24.0), True, pitch),
    ]
    parent_preds = [round(loaded.predict(s).xg, 10) for s in shots]

    code = (
        "import json; "
        "from analytics.xg.model import LogisticXGModel, extract_shot_features; "
        "from simulation.coordinates import Position2D; "
        "from simulation.pitch import Pitch; "
        f"m = LogisticXGModel.load({str(DEFAULT_XG_ARTIFACT_PATH)!r}); "
        "p = Pitch(); "
        "shots = ["
        "extract_shot_features(Position2D(x=99.0, y=34.0), True, p), "
        "extract_shot_features(Position2D(x=94.0, y=34.0), True, p, shot_type='penalty'), "
        "extract_shot_features(Position2D(x=96.0, y=32.0), True, p, body_part='head', under_pressure=True), "
        "extract_shot_features(Position2D(x=78.0, y=24.0), True, p)"
        "]; "
        "print(json.dumps([round(m.predict(s).xg, 10) for s in shots]))"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    fresh_preds = json.loads(proc.stdout.strip())
    assert fresh_preds == parent_preds
    assert isinstance(LogisticXGModel.load(DEFAULT_XG_ARTIFACT_PATH), LogisticXGModel)
