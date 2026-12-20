"""Unit and integration tests for Step 18 behavioural fidelity & realism evaluation (§20)."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
import pytest

from player_model.behaviour import build_behavioural_dataset, split_behaviour_by_matches
from player_model.behaviour.schemas import BehaviouralConfig
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import ProfileGenerationConfig
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from tactics.formations import create_twenty_two_players
from training.evaluation import (
    ComparativeFidelityReport,
    FidelityEvaluationConfig,
    PolicyVariant,
    RealismThresholdConfig,
    assign_reference_lineups,
    compare_policy_variants,
    compute_confidence_interval,
    distribution_jsd,
    earth_movers_distance_1d,
    evaluate_policy_variant,
    pearson_correlation,
    smoothed_kl_divergence,
)
from training.evaluation.__main__ import main
from training.imitation import ImitationTrainingConfig, train_imitation_model


def _make_eval_bundle() -> IngestedDatasetBundle:
    provenance = DataProvenance(
        provider="synthetic_test",
        source_url_or_id="test://eval_fixture",
        retrieval_date="2026-12-18",
        competition="Test League",
        season="2025/26",
        data_version="v1",
        license_reference="Test-only",
        known_coverage_limitations=(),
        is_synthetic_test_fixture=True,
    )
    roles = (
        PlayerRole.GK,
        PlayerRole.RB,
        PlayerRole.CB,
        PlayerRole.CB,
        PlayerRole.LB,
        PlayerRole.CDM,
        PlayerRole.CM,
        PlayerRole.CM,
        PlayerRole.RW,
        PlayerRole.LW,
        PlayerRole.ST,
    )
    identities: list[PlayerIdentityRecord] = []
    season_stats: list[RawSeasonStatsRecord] = []
    home_xi: list[str] = []
    away_xi: list[str] = []
    for team_id, xi in (("h1", home_xi), ("a1", away_xi)):
        for idx, role in enumerate(roles):
            pid = f"{team_id}_{idx:02d}"
            xi.append(pid)
            identities.append(
                PlayerIdentityRecord(
                    player_id=pid,
                    player_name=f"{team_id.upper()} {idx}",
                    team_id=team_id,
                    team_name=team_id.upper(),
                    competition="Test League",
                    season="2025/26",
                    primary_position=role.value,
                    canonical_role=role,
                )
            )
            season_stats.append(
                RawSeasonStatsRecord(
                    player_id=pid,
                    team_id=team_id,
                    competition="Test League",
                    season="2025/26",
                    minutes_played=270.0,
                    appearances=3,
                    starts=3,
                    goals=1 if role == PlayerRole.ST else 0,
                    shots=5 if role == PlayerRole.ST else 1,
                    shots_on_target=2 if role == PlayerRole.ST else 0,
                    xg=1.1 if role == PlayerRole.ST else 0.1,
                    passes_attempted=25,
                    passes_completed=20,
                    progressive_passes=5,
                    key_passes=2,
                    crosses=1 if role in {PlayerRole.RW, PlayerRole.LW} else 0,
                    dribbles_attempted=5 if role in {PlayerRole.RW, PlayerRole.ST} else 2,
                    dribbles_completed=4 if role in {PlayerRole.RW, PlayerRole.ST} else 1,
                    tackles=3,
                    interceptions=2,
                    pressures=6,
                    defensive_actions=5,
                    fouls_committed=1,
                )
            )

    events: list[IngestedEventRecord] = []
    seq = 0
    all_xi = tuple([*home_xi, *away_xi])
    for match_id in ("m1", "m2", "m3"):
        for rep in range(4):
            for idx, pid in enumerate(all_xi):
                team = "h1" if pid.startswith("h1") else "a1"
                slot = idx % 11
                seq += 1
                is_shot = (rep == 0 and slot in {8, 9, 10})
                is_pass = not is_shot and ((rep + slot) % 2 == 0 or slot == 0)
                start_x = 12.0 + (slot * 6.5)
                start_y = 14.0 + ((slot * 11.0) % 40.0)
                events.append(
                    IngestedEventRecord(
                        event_id=f"{match_id}_ev_{seq}",
                        match_id=match_id,
                        period=1 + (rep % 2),
                        timestamp_seconds=15.0 + rep * 60.0 + idx * 2.0,
                        player_id=pid,
                        team_id=team,
                        event_type="Pass" if is_pass else ("Shot" if is_shot else "Carry"),
                        start_x_m=start_x,
                        start_y_m=start_y,
                        end_x_m=104.0 if is_shot else min(100.0, start_x + 11.0),
                        end_y_m=34.0 if is_shot else min(64.0, start_y + 2.0),
                        outcome="complete" if is_pass else "Complete",
                        shot_outcome="Saved" if is_shot else None,
                        xg=0.18 if is_shot else None,
                        under_pressure=(rep % 3 == 0),
                    )
                )
    matches = tuple(
        IngestedMatchRecord(
            match_id=mid,
            competition="Test League",
            season="2025/26",
            home_team_id="h1",
            home_team_name="Home",
            away_team_id="a1",
            away_team_name="Away",
            home_starting_xi=tuple(home_xi),
            away_starting_xi=tuple(away_xi),
            duration_seconds=5400.0,
            event_count=len(all_xi) * 4,
        )
        for mid in ("m1", "m2", "m3")
    )
    return IngestedDatasetBundle(
        provenance=provenance,
        matches=matches,
        identities=tuple(identities),
        season_stats=tuple(season_stats),
        events=tuple(events),
    )


def test_statistical_divergence_kl_emd_correlation_ci_and_config_guards() -> None:
    keys = ("pass", "dribble", "shoot")
    p = {"pass": 0.6, "dribble": 0.35, "shoot": 0.05}
    q = {"pass": 0.2, "dribble": 0.80}
    assert distribution_jsd(p, p, keys) == pytest.approx(0.0, abs=1e-9)
    jsd = distribution_jsd(p, q, keys)
    assert jsd is not None and 0.0 < jsd <= 1.0
    assert distribution_jsd({}, p, keys) is None

    kl = smoothed_kl_divergence(p, q, keys)
    assert kl is not None and kl > 0.0
    assert smoothed_kl_divergence(p, p, keys) == pytest.approx(0.0, abs=1e-6)

    assert earth_movers_distance_1d([10.0, 20.0], [10.0, 20.0]) == pytest.approx(0.0)
    assert earth_movers_distance_1d([10.0, 20.0], [30.0, 40.0]) == pytest.approx(20.0)
    assert earth_movers_distance_1d([], [1.0]) is None

    assert pearson_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert pearson_correlation([1.0, 2.0], [1.0, 2.0]) is None
    assert pearson_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None

    ci = compute_confidence_interval([10.0, 12.0, 14.0])
    assert ci.mean == pytest.approx(12.0)
    assert ci.std == pytest.approx(2.0)
    assert ci.ci95_low < ci.mean < ci.ci95_high

    with pytest.raises(ValidationError):
        FidelityEvaluationConfig(seeds=(42,))
    with pytest.raises(ValidationError):
        RealismThresholdConfig(shots_min=10.0, shots_max=5.0)


def test_assign_reference_lineups_and_multi_seed_comparative_evaluation() -> None:
    bundle = _make_eval_bundle()
    stat_cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=1),
        require_real_data=False,
    )
    stat_profiles = {p.player_id: p for p in stat_cohort.profiles}
    dataset = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=20.0, min_cohort_size=1),
        require_real_data=False,
    )
    split = split_behaviour_by_matches(dataset, val_match_ids=("m2",), test_match_ids=("m3",))
    trained = train_imitation_model(
        split, config=ImitationTrainingConfig(epochs=20, batch_size=32, seed=42)
    )

    pitch = Pitch()
    sim_players = create_twenty_two_players("home", "away", pitch=pitch)
    sim_to_ref, bound_stats, bound_beh = assign_reference_lineups(
        sim_players, stat_profiles=stat_profiles, reference_dataset=split.train
    )
    assert len(sim_to_ref) == 22
    assert len(set(sim_to_ref[p.player_id] for p in sim_players if p.team_id == "home")) == 11
    assert len(bound_stats) == 22 and len(bound_beh) == 22

    eval_cfg = FidelityEvaluationConfig(
        seeds=(5, 6),
        max_ticks_per_match=160,
        nominal_half_seconds=30.0,
        verify_replay=True,
        thresholds=RealismThresholdConfig(max_action_jsd=0.60, pass_completion_min=0.0),
    )
    report = compare_policy_variants(
        [PolicyVariant.FULL_UTILITY, PolicyVariant.IMITATION, PolicyVariant.IMITATION_PRIOR],
        reference_dataset=split.test,
        baseline_variant=PolicyVariant.ROLE_ONLY_UTILITY,
        conditioning_dataset=split.train,
        stat_profiles=stat_profiles,
        imitation_model=trained.model,
        eval_config=eval_cfg,
    )

    assert report.reference_match_ids == ("m3",)
    for res in report.variant_results.values():
        assert res.total_illegal_possession == 0
        assert res.total_boundary_violations == 0
        assert res.total_replay_mismatches == 0
        assert all(sr.replay_verified for sr in res.seed_reports)
        assert res.shots_ci.n == 2
        assert res.fidelity.action_distribution_kl is not None
        assert res.fidelity.spatial_emd_x_m is not None

    # Strict out-of-range thresholds cause realism_checks_passed=False deterministically.
    strict_cfg = eval_cfg.model_copy(
        update={
            "verify_replay": False,
            "thresholds": RealismThresholdConfig(shots_min=50.0, shots_max=80.0, max_action_jsd=0.0001),
        }
    )
    strict_res = evaluate_policy_variant(
        PolicyVariant.IMITATION,
        reference_dataset=split.test,
        conditioning_dataset=split.train,
        stat_profiles=stat_profiles,
        imitation_model=trained.model,
        eval_config=strict_cfg,
    )
    assert strict_res.realism_checks_passed is False
    assert any("shots_mean=" in item for item in strict_res.failed_checks)
    assert any("action_jsd=" in item for item in strict_res.failed_checks)


def test_real_bundesliga_evaluation_cli_end_to_end(tmp_path: Path, capsys) -> None:
    beh_path = Path("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    ckpt_dir = Path("experiments/results/imitation_statsbomb_9_281")
    if not beh_path.exists() or not (ckpt_dir / "imitation_model.pt").exists():
        pytest.skip("Local StatsBomb behaviour dataset or imitation checkpoint not present.")

    out_file = tmp_path / "fidelity_report.json"
    exit_code = main(
        [
            "--behaviour-dataset",
            str(beh_path),
            "--checkpoint",
            str(ckpt_dir),
            "--out-file",
            str(out_file),
            "--seeds",
            "11",
            "22",
            "--max-ticks",
            "160",
        ]
    )
    assert exit_code == 0
    assert out_file.exists()
    out_text = capsys.readouterr().out
    assert "passed_fidelity_claim" in out_text

    loaded = ComparativeFidelityReport.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert loaded.reference_match_ids == ("3895320",)
    for res in loaded.variant_results.values():
        assert res.total_illegal_possession == 0
        assert res.total_boundary_violations == 0
        assert res.total_replay_mismatches == 0
    assert loaded.divergence_improvements_over_baseline["imitation"] > 0.0
