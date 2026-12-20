"""Unit and integration tests for Step 17 behavioural imitation models & policies (§11.3, §18)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from agents.memory import AgentMemory
from agents.observations import (
    AgentObservation,
    ObservedBall,
    ObservedPlayer,
    PassingLaneEstimate,
)
from agents.player_agent import create_imitation_agents
from agents.policies.imitation import ImitationPolicy
from player_model.behaviour import (
    BehaviouralActionLabel,
    BehaviouralConfig,
    CoarseDecisionClass,
    ContextualBehaviourExample,
    PitchZone,
    RiskTier,
    build_behavioural_dataset,
    split_behaviour_by_matches,
)
from player_model.embeddings.conditioning import extract_conditioning_vector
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
from simulation.actions.schemas import (
    DribbleAction,
    GoalkeeperAction,
    PassAction,
    ShootAction,
)
from simulation.ball_state import BallPossessionState
from simulation.config import PhysicsConfig, SimulationConfig
from simulation.coordinates import Position2D, Velocity2D
from simulation.engine import SimulationEngine
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    create_kickoff_world_state,
)
from tactics.formations import create_twenty_two_players
from tactics.instructions import TeamInstruction
from training.imitation import (
    IMITATION_FEATURE_NAMES,
    ImitationTrainingConfig,
    encode_example_features,
    encode_observation_features,
    load_imitation_checkpoint,
    save_imitation_checkpoint,
    train_imitation_model,
)
from training.imitation.__main__ import main


def _make_imitation_bundle() -> IngestedDatasetBundle:
    provenance = DataProvenance(
        provider="synthetic_test",
        source_url_or_id="test://imitation_fixture",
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
                    goals=3 if role == PlayerRole.ST else 0,
                    shots=12 if role == PlayerRole.ST else 1,
                    shots_on_target=8 if role == PlayerRole.ST else 0,
                    xg=2.4 if role == PlayerRole.ST else 0.1,
                    passes_attempted=30 if role == PlayerRole.CDM else 15,
                    passes_completed=27 if role == PlayerRole.CDM else 12,
                    progressive_passes=8 if role == PlayerRole.CDM else 3,
                    key_passes=2,
                    crosses=0,
                    dribbles_attempted=12 if role == PlayerRole.RW else 1,
                    dribbles_completed=10 if role == PlayerRole.RW else 1,
                    tackles=3,
                    interceptions=2,
                    pressures=5,
                    defensive_actions=5,
                    fouls_committed=1,
                )
            )

    events: list[IngestedEventRecord] = []
    seq = 0
    for match_idx, match_id in enumerate(("m1", "m2", "m3")):
        t_base = 10.0
        for rep in range(18):
            seq += 1
            # CDM (h1_05) consistently passes safely in midfield AND in the attacking third.
            pass_x = 84.0 + (rep % 4) if rep % 2 == 0 else 48.0 + (rep % 6)
            events.append(
                IngestedEventRecord(
                    event_id=f"{match_id}_cdm_p_{seq}",
                    match_id=match_id,
                    period=1,
                    timestamp_seconds=t_base + rep * 20.0,
                    player_id="h1_05",
                    team_id="h1",
                    event_type="Pass",
                    start_x_m=pass_x,
                    start_y_m=30.0 + (rep % 5),
                    end_x_m=min(102.0, pass_x + 8.0),
                    end_y_m=32.0 + (rep % 5),
                    outcome="complete",
                    under_pressure=(rep % 2 == 0),
                )
            )
            seq += 1
            # ST (h1_10) consistently shoots near box.
            events.append(
                IngestedEventRecord(
                    event_id=f"{match_id}_st_sh_{seq}",
                    match_id=match_id,
                    period=1 + (rep % 2),
                    timestamp_seconds=t_base + rep * 20.0 + 5.0,
                    player_id="h1_10",
                    team_id="h1",
                    event_type="Shot",
                    start_x_m=86.0 + (rep % 4),
                    start_y_m=32.0 + (rep % 4),
                    end_x_m=105.0,
                    end_y_m=34.0,
                    shot_outcome="Saved",
                    xg=0.22,
                    under_pressure=True,
                )
            )
            seq += 1
            # RW (h1_08) consistently dribbles/carries on right wing.
            events.append(
                IngestedEventRecord(
                    event_id=f"{match_id}_rw_dr_{seq}",
                    match_id=match_id,
                    period=1,
                    timestamp_seconds=t_base + rep * 20.0 + 10.0,
                    player_id="h1_08",
                    team_id="h1",
                    event_type="Carry" if rep % 2 == 0 else "Dribble",
                    start_x_m=66.0 + (rep % 5),
                    start_y_m=12.0 + (rep % 4),
                    end_x_m=76.0 + (rep % 5),
                    end_y_m=14.0 + (rep % 4),
                    outcome="Complete",
                    under_pressure=(rep % 3 == 0),
                )
            )
            seq += 1
            # CB (h1_02) deep inside box clears under heavy pressure occasionally.
            events.append(
                IngestedEventRecord(
                    event_id=f"{match_id}_cb_cl_{seq}",
                    match_id=match_id,
                    period=2,
                    timestamp_seconds=t_base + rep * 20.0 + 14.0,
                    player_id="h1_02",
                    team_id="h1",
                    event_type="Clearance" if rep % 3 == 0 else "Pass",
                    start_x_m=12.0 + (rep % 3),
                    start_y_m=32.0,
                    end_x_m=35.0,
                    end_y_m=28.0,
                    outcome="complete",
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
            event_count=72,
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


def _make_live_observation(
    *,
    player_id: str = "h1_05",
    role: PlayerRole = PlayerRole.CDM,
    own_pos: Position2D = Position2D(x=80.0, y=20.0),
    attacks_positive_x: bool = True,
    period: MatchPeriod = MatchPeriod.FIRST_HALF,
    match_minute: int = 30,
    home_score: int = 2,
    away_score: int = 1,
    has_ball: bool = True,
    defender_dist_m: float = 2.5,
    passing_lanes: tuple[PassingLaneEstimate, ...] = (),
) -> AgentObservation:
    pitch = Pitch()
    own_goal = pitch.west_goal.center if attacks_positive_x else pitch.east_goal.center
    att_goal = pitch.east_goal.center if attacks_positive_x else pitch.west_goal.center
    dx = att_goal.x - own_pos.x
    dy = att_goal.y - own_pos.y
    def_x = own_pos.x + (defender_dist_m if attacks_positive_x else -defender_dist_m)
    defenders = (
        (
            ObservedPlayer(
                player_id="away_6",
                team_id="away",
                role=PlayerRole.CDM,
                position=pitch.clamp_position(Position2D(x=def_x, y=own_pos.y)),
                velocity=Velocity2D(),
                distance_m=defender_dist_m,
                seen_tick=10,
            ),
        )
        if defender_dist_m < 12.0
        else ()
    )
    return AgentObservation(
        player_id=player_id,
        team_id="h1",
        role=role,
        tick=10,
        period=period,
        play_phase=MatchPlayPhase.LIVE,
        match_minute=match_minute,
        home_score=home_score,
        away_score=away_score,
        home_attacks_positive_x=True,
        attacks_positive_x=attacks_positive_x,
        own_position=own_pos,
        own_velocity=Velocity2D(),
        facing_angle=math.atan2(dy, dx),
        stamina=90.0,
        has_ball=has_ball,
        is_restart_taker=False,
        own_goal_position=own_goal,
        attacking_goal_position=att_goal,
        distance_to_goal_m=float(math.hypot(dx, dy)),
        angle_to_goal_rad=math.atan2(dy, dx),
        ball=ObservedBall(
            position=own_pos,
            velocity=Velocity2D(),
            height=0.0,
            possession_state=(
                BallPossessionState.CONTROLLED if has_ball else BallPossessionState.FREE
            ),
            owner_id=player_id if has_ball else None,
            seen_tick=10,
        ),
        passing_lanes=passing_lanes,
        nearby_defenders=defenders,
    )


def test_zero_skew_feature_encoding_across_events_and_swapped_halves() -> None:
    pitch = Pitch()
    cond = extract_conditioning_vector(None, PlayerRole.CAM)
    ex = ContextualBehaviourExample(
        example_id="m1:e1",
        match_id="m1",
        event_id="e1",
        period=2,
        timestamp_seconds=1800.0,
        player_id="h1_05",
        team_id="h1",
        canonical_role=PlayerRole.CAM,
        is_home=True,
        start_x_m=80.0,
        start_y_m=20.0,
        pitch_zone=PitchZone.ATT_RIGHT,
        distance_to_goal_m=28.65,
        angle_to_goal_rad=0.45,
        under_pressure=True,
        own_score=2,
        opponent_score=1,
        score_diff=1,
        action_label=BehaviouralActionLabel.PASS,
        coarse_decision=CoarseDecisionClass.PASS,
        raw_event_type="Pass",
        risk_tier=RiskTier.LOW,
    )
    obs_first_side = _make_live_observation(
        role=PlayerRole.CAM,
        own_pos=Position2D(x=80.0, y=20.0),
        attacks_positive_x=True,
        period=MatchPeriod.SECOND_HALF,
        match_minute=30,
        home_score=2,
        away_score=1,
        defender_dist_m=2.5,
    )
    # Away perspective attacking -x at mirrored (105 - 80 = 25, 68 - 20 = 48) leading 2-1.
    obs_swapped = _make_live_observation(
        role=PlayerRole.CAM,
        own_pos=Position2D(x=25.0, y=48.0),
        attacks_positive_x=False,
        period=MatchPeriod.SECOND_HALF,
        match_minute=30,
        home_score=1,
        away_score=2,
        defender_dist_m=2.5,
    )

    vec_ex = encode_example_features(ex, cond)
    vec_pos = encode_observation_features(obs_first_side, cond, pitch)
    vec_neg = encode_observation_features(obs_swapped, cond, pitch)

    assert len(vec_ex) == len(IMITATION_FEATURE_NAMES) == 37
    assert np.allclose(vec_ex, vec_pos, atol=1e-5)
    assert np.allclose(vec_pos, vec_neg, atol=1e-5)


def test_imitation_training_learns_conditioned_actions_and_reproduces_deterministically(
    tmp_path: Path,
) -> None:
    bundle = _make_imitation_bundle()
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
    cfg = ImitationTrainingConfig(epochs=35, batch_size=32, seed=42, hidden_dim=48)

    run1 = train_imitation_model(split, config=cfg, stat_profiles=stat_profiles)
    run2 = train_imitation_model(split, config=cfg, stat_profiles=stat_profiles)

    # Identical seeds produce bit-exact model parameters and metrics.
    for p1, p2 in zip(run1.model.parameters(), run2.model.parameters()):
        assert torch.equal(p1, p2)
    assert run1.metadata.test_metrics is not None
    assert run1.metadata.test_metrics == run2.metadata.test_metrics
    assert run1.metadata.test_metrics.action_accuracy >= 0.75
    assert run1.metadata.test_metrics.action_nll < 0.70
    assert run1.metadata.test_metrics.action_distribution_jsd <= 0.15

    # Checkpoint serialization, model card, and reload fidelity.
    ckpt_weights = save_imitation_checkpoint(run1, tmp_path / "ckpt")
    assert ckpt_weights.exists()
    assert (tmp_path / "ckpt" / "model_card.md").exists()
    reloaded = load_imitation_checkpoint(tmp_path / "ckpt")
    assert reloaded.metadata == run1.metadata

    # Same attacking-box observation yields distinct P(a_t | o_t, z_i) per player identity.
    pitch = Pitch()
    physics = PhysicsConfig()
    same_obs = _make_live_observation(
        player_id="shared",
        role=PlayerRole.CAM,
        own_pos=Position2D(x=86.0, y=34.0),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="h1_09",
                target_position=Position2D(x=90.0, y=42.0),
                distance_m=8.94,
                interception_risk=0.10,
            ),
        ),
    )
    striker_beh = split.train.get_player_behaviour("h1_10")
    cdm_beh = split.train.get_player_behaviour("h1_05")
    pred_striker = ImitationPolicy(
        pitch,
        physics,
        reloaded.model,
        profile=stat_profiles["h1_10"],
        behaviour_profile=striker_beh,
    ).predict(same_obs)
    pred_cdm = ImitationPolicy(
        pitch,
        physics,
        reloaded.model,
        profile=stat_profiles["h1_05"],
        behaviour_profile=cdm_beh,
    ).predict(same_obs)
    assert pred_striker.action_probs["shoot"] > pred_cdm.action_probs["shoot"]
    assert pred_cdm.action_probs["pass"] > pred_striker.action_probs["pass"]


def test_imitation_policy_modes_prior_blend_and_engine_determinism(tmp_path: Path) -> None:
    bundle = _make_imitation_bundle()
    dataset = build_behavioural_dataset(
        bundle,
        config=BehaviouralConfig(smoothing_k_decisions=20.0, min_cohort_size=1),
        require_real_data=False,
    )
    split = split_behaviour_by_matches(dataset, val_match_ids=("m2",), test_match_ids=("m3",))
    trained = train_imitation_model(
        split, config=ImitationTrainingConfig(epochs=45, batch_size=32, seed=7)
    )
    ckpt_dir = tmp_path / "pol_ckpt"
    save_imitation_checkpoint(trained, ckpt_dir)

    config = SimulationConfig()
    pitch = Pitch(config=config.pitch)
    physics = config.physics
    st_beh = split.train.get_player_behaviour("h1_10")
    cdm_beh = split.train.get_player_behaviour("h1_05")
    rw_beh = split.train.get_player_behaviour("h1_08")

    # Identical (x=87, y=34) attacking box scenario: striker shoots, CDM passes.
    box_lanes = (
        PassingLaneEstimate(
            teammate_id="h1_09",
            target_position=Position2D(x=92.0, y=28.0),
            distance_m=7.81,
            interception_risk=0.08,
        ),
    )
    obs_box_st = _make_live_observation(
        player_id="h1_10",
        role=PlayerRole.ST,
        own_pos=Position2D(x=87.0, y=34.0),
        passing_lanes=box_lanes,
    )
    obs_box_cdm = _make_live_observation(
        player_id="h1_05",
        role=PlayerRole.CDM,
        own_pos=Position2D(x=87.0, y=34.0),
        passing_lanes=box_lanes,
    )
    st_pol = ImitationPolicy.from_checkpoint(ckpt_dir, pitch, physics, behaviour_profile=st_beh)
    cdm_pol = ImitationPolicy.from_checkpoint(ckpt_dir, pitch, physics, behaviour_profile=cdm_beh)
    rw_pol = ImitationPolicy.from_checkpoint(ckpt_dir, pitch, physics, behaviour_profile=rw_beh)
    assert isinstance(st_pol.select_action(obs_box_st, TeamInstruction(), AgentMemory()), ShootAction)
    assert isinstance(cdm_pol.select_action(obs_box_cdm, TeamInstruction(), AgentMemory()), PassAction)
    obs_wing = _make_live_observation(
        player_id="h1_08",
        role=PlayerRole.RW,
        own_pos=Position2D(x=68.0, y=13.0),
        passing_lanes=box_lanes,
    )
    assert isinstance(rw_pol.select_action(obs_wing, TeamInstruction(), AgentMemory()), DribbleAction)

    # Prior blend fuses UtilityPolicy scores with imitation log-priors and preserves GK delegation.
    rw_blend = ImitationPolicy(
        pitch,
        physics,
        trained.model,
        behaviour_profile=rw_beh,
        prior_blend_weight=2.0,
    )
    gk_obs = _make_live_observation(
        player_id="h1_00",
        role=PlayerRole.GK,
        own_pos=Position2D(x=5.0, y=34.0),
        has_ball=False,
        defender_dist_m=50.0,
    )
    assert isinstance(rw_blend.select_action(gk_obs, TeamInstruction(), AgentMemory()), GoalkeeperAction)

    # Seeded stochastic mode stays reproducible on repeated runs with the same seed.
    rw_stoch_a = ImitationPolicy(pitch, physics, trained.model, behaviour_profile=rw_beh, stochastic=True, seed=99)
    rw_stoch_b = ImitationPolicy(pitch, physics, trained.model, behaviour_profile=rw_beh, stochastic=True, seed=99)
    actions_a = [rw_stoch_a.select_action(obs_wing, TeamInstruction(), AgentMemory()) for _ in range(5)]
    actions_b = [rw_stoch_b.select_action(obs_wing, TeamInstruction(), AgentMemory()) for _ in range(5)]
    assert actions_a == actions_b

    # 22-agent LIVE SimulationEngine runs deterministically & order-independently with create_imitation_agents.
    base_players = create_twenty_two_players("home", "away", pitch=pitch)
    players = tuple(
        p.model_copy(update={"x": 52.3, "y": 34.0}) if p.player_id == "home_09" else p
        for p in base_players
    )
    initial_world = create_kickoff_world_state(
        match_id="imitation_engine_test",
        players=players,
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        taker_id="home_09",
    )

    def _run(*, reverse_players: bool = False, reverse_engine_order: bool = False):
        src_players = tuple(reversed(players)) if reverse_players else players
        agents = create_imitation_agents(
            src_players, pitch=pitch, model=trained.model, physics=physics, prior_blend_weight=0.5
        )
        agent_seq = list(reversed(list(agents.values()))) if reverse_engine_order else agents
        engine = SimulationEngine(
            initial_world=initial_world,
            agents=agent_seq,
            config=config,
            pitch=pitch,
        )
        for _ in range(25):
            res = engine.step()
        return res.world

    w_base = _run()
    assert w_base.play_phase == MatchPlayPhase.LIVE
    assert w_base == _run(reverse_players=True, reverse_engine_order=True)


def test_real_bundesliga_imitation_cli_calibration(tmp_path: Path, capsys) -> None:
    real_beh = Path("data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz")
    if not real_beh.exists():
        pytest.skip("Local StatsBomb behaviour dataset not present on disk.")
    out_dir = tmp_path / "bundesliga_imitation"
    exit_code = main(
        [
            "--behaviour-dataset",
            str(real_beh),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "15",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    out_str = capsys.readouterr().out
    assert "action_distribution_jsd" in out_str
    reloaded = load_imitation_checkpoint(out_dir)
    assert reloaded.metadata.test_metrics is not None
    assert reloaded.metadata.test_metrics.action_ece < 0.20
    assert reloaded.metadata.test_metrics.action_distribution_jsd < 0.05
    assert (out_dir / "model_card.md").exists()
