"""Unit and integration tests for Step 16 behavioural event data pipeline (§6.1C, §7.4, §7.7, §11.3)."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from agents.memory import AgentMemory
from agents.observations import AgentObservation, ObservedBall, ObservedPlayer, PassingLaneEstimate
from agents.player_agent import create_utility_agents
from agents.policies.utility import UtilityPolicy
from player_model.behaviour import (
    BehaviouralActionLabel,
    BehaviouralConfig,
    PassDirectionBin,
    PassLengthBin,
    PitchZone,
    RiskTier,
    assert_disjoint_splits,
    build_behavioural_dataset,
    build_contextual_behaviour_examples,
    classify_pitch_zone,
    export_examples_parquet,
    load_behavioural_dataset,
    save_behavioural_dataset,
    select_player_behaviour,
    split_behaviour_by_matches,
    split_behaviour_by_players,
    split_behaviour_temporal,
)
from player_model.behaviour.__main__ import main
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.storage import load_ingested_dataset
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import ProfileGenerationConfig
from player_model.profiles.storage import select_player_profile
from simulation.actions.schemas import DribbleAction, PassAction
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig
from simulation.coordinates import Position2D, Velocity2D
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import MatchPeriod, MatchPlayPhase
from tactics.formations import create_twenty_two_players
from tactics.instructions import TeamInstruction


def _make_behaviour_bundle(*, synthetic_label: bool = True) -> IngestedDatasetBundle:
    provenance = DataProvenance(
        provider="synthetic_test" if synthetic_label else "test_real_mock",
        source_url_or_id="test://behaviour_fixture",
        retrieval_date="2026-12-18",
        competition="Test League",
        season="2025/26",
        data_version="v1",
        license_reference="Test-only",
        known_coverage_limitations=(),
        is_synthetic_test_fixture=synthetic_label,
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
    for team_id, team_name, xi in (("h1", "Home", home_xi), ("a1", "Away", away_xi)):
        for idx, role in enumerate(roles):
            pid = f"{team_id}_{idx:02d}"
            xi.append(pid)
            identities.append(
                PlayerIdentityRecord(
                    player_id=pid,
                    player_name=f"{team_name} {idx}",
                    team_id=team_id,
                    team_name=team_name,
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
                    minutes_played=180.0,
                    appearances=2,
                    starts=2,
                    goals=1 if role == PlayerRole.ST else 0,
                    shots=4 if role in {PlayerRole.ST, PlayerRole.RW} else 0,
                    shots_on_target=2 if role == PlayerRole.ST else 0,
                    xg=0.8 if role == PlayerRole.ST else 0.1,
                    passes_attempted=24,
                    passes_completed=20,
                    progressive_passes=5,
                    key_passes=2,
                    crosses=2 if role == PlayerRole.RW else 0,
                    dribbles_attempted=4 if role == PlayerRole.RW else 1,
                    dribbles_completed=3 if role == PlayerRole.RW else 1,
                    tackles=3 if role == PlayerRole.CDM else 1,
                    interceptions=2 if role == PlayerRole.CDM else 0,
                    pressures=6 if role in {PlayerRole.CDM, PlayerRole.RW} else 2,
                    defensive_actions=5 if role == PlayerRole.CDM else 1,
                    fouls_committed=1,
                )
            )

    # Match 1: CDM (h1_05) plays safe short/backward passes + tackles; RW (h1_08) carries, dribbles, crosses, shoots.
    # Match 2: RW shoots more under score pressure and scores once cleanly verifying chronological score_diff tracking.
    events = (
        # Passive Ball Receipt* sets previous context cleanly without creating an example.
        IngestedEventRecord(
            event_id="m1_r0",
            match_id="m1",
            period=1,
            timestamp_seconds=10.0,
            player_id="h1_05",
            team_id="h1",
            event_type="Ball Receipt*",
            start_x_m=42.0,
            start_y_m=34.0,
        ),
        IngestedEventRecord(
            event_id="m1_p1",
            match_id="m1",
            period=1,
            timestamp_seconds=11.0,
            player_id="h1_05",
            team_id="h1",
            event_type="Pass",
            start_x_m=42.0,
            start_y_m=34.0,
            end_x_m=38.0,
            end_y_m=34.0,
            outcome="complete",
            under_pressure=False,
        ),
        IngestedEventRecord(
            event_id="m1_p2",
            match_id="m1",
            period=1,
            timestamp_seconds=20.0,
            player_id="h1_05",
            team_id="h1",
            event_type="Pass",
            start_x_m=48.0,
            start_y_m=32.0,
            end_x_m=56.0,
            end_y_m=36.0,
            outcome="complete",
            under_pressure=False,
        ),
        IngestedEventRecord(
            event_id="m1_d1",
            match_id="m1",
            period=1,
            timestamp_seconds=35.0,
            player_id="h1_05",
            team_id="h1",
            event_type="Interception",
            start_x_m=30.0,
            start_y_m=34.0,
            outcome="Won",
        ),
        IngestedEventRecord(
            event_id="m1_c1",
            match_id="m1",
            period=1,
            timestamp_seconds=50.0,
            player_id="h1_08",
            team_id="h1",
            event_type="Carry",
            start_x_m=62.0,
            start_y_m=12.0,
            end_x_m=76.0,
            end_y_m=10.0,
            under_pressure=True,
        ),
        IngestedEventRecord(
            event_id="m1_dr1",
            match_id="m1",
            period=1,
            timestamp_seconds=52.0,
            player_id="h1_08",
            team_id="h1",
            event_type="Dribble",
            start_x_m=76.0,
            start_y_m=10.0,
            outcome="Complete",
            under_pressure=True,
        ),
        IngestedEventRecord(
            event_id="m1_cr1",
            match_id="m1",
            period=1,
            timestamp_seconds=54.0,
            player_id="h1_08",
            team_id="h1",
            event_type="Pass",
            start_x_m=84.0,
            start_y_m=8.0,
            end_x_m=95.0,
            end_y_m=34.0,
            outcome="complete",
            under_pressure=True,
            pass_type="High Pass",
        ),
        IngestedEventRecord(
            event_id="m1_sh1",
            match_id="m1",
            period=1,
            timestamp_seconds=70.0,
            player_id="a1_10",
            team_id="a1",
            event_type="Shot",
            start_x_m=90.0,
            start_y_m=34.0,
            end_x_m=105.0,
            end_y_m=34.0,
            shot_outcome="Goal",
            xg=0.45,
        ),
        IngestedEventRecord(
            event_id="m1_p3",
            match_id="m1",
            period=1,
            timestamp_seconds=95.0,
            player_id="h1_08",
            team_id="h1",
            event_type="Pass",
            start_x_m=75.0,
            start_y_m=20.0,
            end_x_m=90.0,
            end_y_m=30.0,
            outcome="complete",
            under_pressure=True,
        ),
        # Match 2 events for split testing
        IngestedEventRecord(
            event_id="m2_sh1",
            match_id="m2",
            period=2,
            timestamp_seconds=300.0,
            player_id="h1_08",
            team_id="h1",
            event_type="Shot",
            start_x_m=88.0,
            start_y_m=28.0,
            end_x_m=105.0,
            end_y_m=34.0,
            shot_outcome="Goal",
            xg=0.35,
        ),
        IngestedEventRecord(
            event_id="m2_p1",
            match_id="m2",
            period=2,
            timestamp_seconds=340.0,
            player_id="h1_06",
            team_id="h1",
            event_type="Pass",
            start_x_m=52.0,
            start_y_m=34.0,
            end_x_m=55.0,
            end_y_m=58.0,
            outcome="complete",
            under_pressure=False,
        ),
        IngestedEventRecord(
            event_id="m2_pr1",
            match_id="m2",
            period=2,
            timestamp_seconds=360.0,
            player_id="h1_05",
            team_id="h1",
            event_type="Pressure",
            start_x_m=48.0,
            start_y_m=40.0,
        ),
    )

    matches = (
        IngestedMatchRecord(
            match_id="m1",
            competition="Test League",
            season="2025/26",
            home_team_id="h1",
            home_team_name="Home",
            away_team_id="a1",
            away_team_name="Away",
            home_starting_xi=tuple(home_xi),
            away_starting_xi=tuple(away_xi),
            duration_seconds=5400.0,
            event_count=9,
        ),
        IngestedMatchRecord(
            match_id="m2",
            competition="Test League",
            season="2025/26",
            home_team_id="h1",
            home_team_name="Home",
            away_team_id="a1",
            away_team_name="Away",
            home_starting_xi=tuple(home_xi),
            away_starting_xi=tuple(away_xi),
            duration_seconds=5400.0,
            event_count=3,
        ),
    )
    return IngestedDatasetBundle(
        provenance=provenance,
        matches=matches,
        identities=tuple(identities),
        season_stats=tuple(season_stats),
        events=events,
    )


def test_contextual_example_extraction_zones_context_and_real_data_guard() -> None:
    assert classify_pitch_zone(15.0, 58.0) == PitchZone.DEF_LEFT
    assert classify_pitch_zone(52.0, 34.0) == PitchZone.MID_CENTER
    assert classify_pitch_zone(90.0, 8.0) == PitchZone.ATT_RIGHT

    synthetic_bundle = _make_behaviour_bundle(synthetic_label=True)
    with pytest.raises(ValueError, match="Synthetic test fixtures"):
        build_contextual_behaviour_examples(synthetic_bundle, require_real_data=True)

    examples = build_contextual_behaviour_examples(synthetic_bundle, require_real_data=False)
    # 12 raw events minus 1 passive Ball Receipt* -> 11 active decision examples.
    assert len(examples) == 11

    by_id = {ex.event_id: ex for ex in examples}
    p1 = by_id["m1_p1"]
    assert p1.action_label == BehaviouralActionLabel.PASS
    assert p1.pass_direction_bin == PassDirectionBin.BACKWARD
    assert p1.pass_length_bin == PassLengthBin.SHORT
    assert p1.previous_event_type == "Ball Receipt*"
    assert p1.same_team_previous is True
    assert p1.seconds_since_previous_event == pytest.approx(1.0)
    assert p1.risk_tier == RiskTier.LOW

    cross = by_id["m1_cr1"]
    assert cross.is_cross is True
    assert cross.is_progressive is True
    assert cross.risk_tier == RiskTier.HIGH

    # m1_sh1 was taken at 0-0; subsequent m1_p3 reflects h1 trailing 0-1.
    assert by_id["m1_sh1"].score_diff == 0
    assert by_id["m1_p3"].own_score == 0
    assert by_id["m1_p3"].opponent_score == 1
    assert by_id["m1_p3"].score_diff == -1


def test_behavioural_fingerprints_distributions_and_zero_support_nulls() -> None:
    bundle = _make_behaviour_bundle(synthetic_label=True)
    dataset = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=10.0, min_cohort_size=2),
        require_real_data=False,
    )

    rw = select_player_behaviour(dataset, "h1_08")
    cdm = select_player_behaviour(dataset, "h1_05")
    gk = select_player_behaviour(dataset, "h1_00")

    assert rw.dribble_carry_count == 2
    assert rw.shot_count == 1
    assert cdm.dribble_carry_count == 0
    assert (rw.dribble_frequency or 0.0) > (cdm.dribble_frequency or 0.0)
    assert (rw.risk_taking_rate or 0.0) > (cdm.risk_taking_rate or 0.0)
    assert PitchZone.ATT_RIGHT in rw.preferred_attacking_zones
    assert sum(rw.on_ball_action_distribution.values()) == pytest.approx(1.0)
    assert sum(rw.pass_direction_distribution.values()) == pytest.approx(1.0)

    # Zero-event player keeps empirical rates strictly None rather than fabricated values.
    assert gk.decision_count == 0
    assert gk.forward_pass_rate is None
    assert gk.final_third_shoot_rate is None
    assert "low_event_sample_size" in gk.data_quality_notes


def test_leakage_free_match_temporal_and_player_splits() -> None:
    bundle = _make_behaviour_bundle(synthetic_label=True)
    dataset = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=10.0, min_cohort_size=2),
        require_real_data=False,
    )

    match_split = split_behaviour_by_matches(dataset, test_match_ids=("m2",))
    assert_disjoint_splits(match_split)
    assert match_split.train.match_ids == ("m1",)
    assert match_split.test.match_ids == ("m2",)
    # RW (h1_08) scored in m2; train profile derived strictly from m1 shows 0 shots!
    train_rw = select_player_behaviour(match_split.train, "h1_08")
    assert train_rw.shot_count == 0
    assert train_rw.match_count == 1

    temporal_split = split_behaviour_temporal(dataset, train_fraction=0.60, val_fraction=0.20)
    assert_disjoint_splits(temporal_split)
    assert len(temporal_split.train.examples) + len(temporal_split.validation.examples) + len(temporal_split.test.examples) == len(dataset.examples)

    player_split = split_behaviour_by_players(dataset, test_player_ids=("h1_08",))
    assert_disjoint_splits(player_split)
    assert player_split.train.get_player_behaviour("h1_08") is None
    assert all(ex.player_id != "h1_08" for ex in player_split.train.examples)


def test_stats_only_vs_stats_plus_event_behaviour_ablation() -> None:
    bundle = _make_behaviour_bundle(synthetic_label=True)
    stat_cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=1),
        require_real_data=False,
    )
    stat_profile = select_player_profile(stat_cohort, "h1_06")
    beh_dataset = build_behavioural_dataset(bundle, require_real_data=False)
    beh_rw = select_player_behaviour(beh_dataset, "h1_08")

    # Neutral role CM stats profile vs stats_only vs high-dribble/risk event behaviour overlay.
    cond_stats_only = extract_conditioning_vector(
        stat_profile, PlayerRole.CM, include_behaviour=False
    )
    assert cond_stats_only.behaviour_mode == "stats_only"
    assert "dribble_tendency" in cond_stats_only.defaulted_fields

    high_dribble_beh = beh_rw.model_copy(
        update={
            "canonical_role": PlayerRole.CM,
            "normalized_tendencies": {
                **beh_rw.normalized_tendencies,
                "dribble_tendency": 0.96,
                "safe_pass_tendency": 0.18,
                "risk_preference": 0.90,
            },
        }
    )
    cond_plus_beh = extract_conditioning_vector(
        stat_profile,
        PlayerRole.CM,
        behaviour_profile=high_dribble_beh,
        include_behaviour=True,
    )
    assert cond_plus_beh.behaviour_mode == "stats_plus_event_behaviour"
    assert abs(cond_plus_beh.dribble_tendency - 0.96) < 1e-9

    pitch = Pitch()
    physics = PhysicsConfig()
    obs = AgentObservation(
        player_id="h1_06",
        team_id="home",
        role=PlayerRole.CM,
        tick=10,
        period=MatchPeriod.FIRST_HALF,
        play_phase=MatchPlayPhase.LIVE,
        match_minute=20,
        home_score=0,
        away_score=0,
        home_attacks_positive_x=True,
        attacks_positive_x=True,
        own_position=Position2D(x=63.0, y=34.0),
        own_velocity=Velocity2D(),
        facing_angle=0.0,
        stamina=92.0,
        has_ball=True,
        is_restart_taker=False,
        own_goal_position=pitch.west_goal.center,
        attacking_goal_position=pitch.east_goal.center,
        distance_to_goal_m=42.0,
        angle_to_goal_rad=0.0,
        ball=ObservedBall(
            position=Position2D(x=63.0, y=34.0),
            velocity=Velocity2D(),
            height=0.0,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="h1_06",
            seen_tick=10,
        ),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_4",
                target_position=Position2D(x=68.0, y=42.0),
                distance_m=9.43,
                interception_risk=0.10,
            ),
        ),
        nearby_defenders=(
            ObservedPlayer(
                player_id="away_6",
                team_id="away",
                role=PlayerRole.CDM,
                position=Position2D(x=56.0, y=34.0),
                velocity=Velocity2D(),
                distance_m=7.0,
                seen_tick=10,
            ),
        ),
    )

    instr = TeamInstruction()
    stronger_drib_profile = stat_profile.model_copy(
        update={
            "player_id": "home_06",
            "technical": {**stat_profile.technical, "passing": 0.78, "playmaking": 0.72, "dribbling": 0.58},
        }
    )
    high_carrier_beh = high_dribble_beh.model_copy(
        update={
            "normalized_tendencies": {
                **high_dribble_beh.normalized_tendencies,
                "forward_pass_tendency": 0.25,
            }
        }
    )
    act_stats_same = UtilityPolicy(
        pitch,
        physics,
        profile=stronger_drib_profile,
        include_behaviour=False,
    ).select_action(obs, instr, AgentMemory())
    act_beh_switched = UtilityPolicy(
        pitch,
        physics,
        profile=stronger_drib_profile,
        behaviour_profile=high_carrier_beh,
        include_behaviour=True,
    ).select_action(obs, instr, AgentMemory())
    assert isinstance(act_stats_same, PassAction)
    assert isinstance(act_beh_switched, DribbleAction)

    # Factory forwards behaviour_profiles cleanly across 22 agents.
    sim_players = create_twenty_two_players("home", "away", pitch=pitch)
    agents = create_utility_agents(
        sim_players,
        pitch=pitch,
        behaviour_profiles={sim_players[6].player_id: high_dribble_beh},
    )
    assert isinstance(agents[sim_players[6].player_id].policy, UtilityPolicy)


def test_storage_parquet_cli_and_real_bundesliga_behaviour_dataset(tmp_path: Path, capsys) -> None:
    bundle = _make_behaviour_bundle(synthetic_label=True)
    dataset = build_behavioural_dataset(bundle, require_real_data=False)

    saved = save_behavioural_dataset(dataset, tmp_path / "beh", export_parquet=True)
    reloaded = load_behavioural_dataset(saved)
    assert reloaded == dataset
    assert (tmp_path / "beh" / "behaviour_summary.json").exists()
    pq_path = tmp_path / "beh" / "behaviour_examples.parquet"
    assert pq_path.exists()
    table = pq.read_table(pq_path)
    assert table.num_rows == len(dataset.examples)
    assert "action_label" in table.column_names

    # Verify standalone export_examples_parquet and missing player error.
    pq_alt = export_examples_parquet(dataset, tmp_path / "alt.parquet")
    assert pq.read_table(pq_alt).num_rows == len(dataset.examples)
    with pytest.raises(KeyError):
        select_player_behaviour(reloaded, "missing_player")

    real_bundle_path = Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")
    if real_bundle_path.exists():
        real_bundle = load_ingested_dataset(real_bundle_path)
        real_ds = build_behavioural_dataset(real_bundle, require_real_data=True)
        wirtz = select_player_behaviour(real_ds, "40724")
        assert wirtz.player_name == "Florian Wirtz"
        assert wirtz.decision_count >= 150
        assert real_ds.source_references.is_synthetic_test_fixture is False
        assert "pass" in wirtz.on_ball_action_distribution
        assert "forward" in wirtz.pass_direction_distribution

        exit_code = main(
            [
                "--bundle",
                str(real_bundle_path),
                "--out-dir",
                str(tmp_path / "real_beh"),
                "--inspect",
                "40724",
            ]
        )
        assert exit_code == 0
        out_text = capsys.readouterr().out
        assert "Florian Wirtz" in out_text
        assert (tmp_path / "real_beh" / "behaviour_dataset.json.gz").exists()
