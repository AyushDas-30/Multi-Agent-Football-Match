"""Unit and integration tests for Step 15 player-conditioned utility AI (§9, §11, §18)."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

from pydantic import ValidationError
import pytest

from agents.memory import AgentMemory
from agents.observations import (
    AgentObservation,
    ObservedBall,
    ObservedPlayer,
    PassingLaneEstimate,
)
from agents.player_agent import create_utility_agents
from agents.policies.utility import UtilityPolicy, UtilityWeightsConfig
from player_model.embeddings.conditioning import (
    PlayerConditioningVector,
    extract_conditioning_vector,
)
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.profiles.generator import generate_player_profiles
from player_model.profiles.schemas import PlayerProfile, ProfileGenerationConfig
from player_model.profiles.storage import load_player_profiles, select_player_profile
from simulation.actions.schemas import (
    ClearAction,
    DribbleAction,
    GoalkeeperAction,
    InterceptAction,
    MoveAction,
    PassAction,
    PressAction,
    ShootAction,
    TackleAction,
)
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PhysicsConfig, SimulationConfig
from simulation.coordinates import Position2D, Velocity2D
from simulation.engine import SimulationEngine
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole
from simulation.world_state import (
    MatchPeriod,
    MatchPlayPhase,
    create_kickoff_world_state,
)
from tactics.controller import create_team_controllers
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import BuildUpStyle, TacticalMode, TeamInstruction
from tactics.roles import (
    RoleAssignmentKind,
    assign_team_role_instructions,
    select_presser_by_arrival_time,
)


@lru_cache(maxsize=8)
def _template_profile(role: PlayerRole = PlayerRole.CAM) -> PlayerProfile:
    prov = DataProvenance(
        provider="synthetic_test",
        source_url_or_id="test://utility",
        retrieval_date="2026-12-18",
        competition="Test League",
        season="2025/26",
        data_version="v1",
        license_reference="Test-only",
        known_coverage_limitations=(),
        is_synthetic_test_fixture=True,
    )
    home_roles = [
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
        role,
    ]
    away_roles = [
        PlayerRole.GK,
        PlayerRole.RB,
        PlayerRole.CB,
        PlayerRole.CB,
        PlayerRole.LB,
        PlayerRole.CM,
        PlayerRole.CM,
        PlayerRole.RM,
        PlayerRole.LM,
        PlayerRole.ST,
        PlayerRole.ST,
    ]
    identities: list[PlayerIdentityRecord] = []
    home_xi: list[str] = []
    away_xi: list[str] = []
    for team_id, team_name, team_roles, xi in (
        ("t1", "Team 1", home_roles, home_xi),
        ("t2", "Team 2", away_roles, away_xi),
    ):
        for idx, r in enumerate(team_roles):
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
                    primary_position=r.value,
                    canonical_role=r,
                )
            )
    stats = tuple(
        RawSeasonStatsRecord(
            player_id=ident.player_id,
            team_id=ident.team_id,
            competition="Test League",
            season="2025/26",
            minutes_played=900.0,
            appearances=10,
            starts=10,
            goals=3,
            shots=12,
            shots_on_target=6,
            xg=2.5,
            passes_attempted=300,
            passes_completed=250,
            progressive_passes=40,
            key_passes=15,
            crosses=8,
            dribbles_attempted=20,
            dribbles_completed=14,
            tackles=15,
            interceptions=10,
            pressures=80,
            defensive_actions=25,
            fouls_committed=5,
        )
        for ident in identities
    )
    bundle = IngestedDatasetBundle(
        provenance=prov,
        matches=(
            IngestedMatchRecord(
                match_id="m1",
                competition="Test League",
                season="2025/26",
                home_team_id="t1",
                home_team_name="Team 1",
                away_team_id="t2",
                away_team_name="Team 2",
                home_starting_xi=tuple(home_xi),
                away_starting_xi=tuple(away_xi),
                duration_seconds=5400.0,
                event_count=0,
            ),
        ),
        identities=tuple(identities),
        season_stats=stats,
        events=(),
    )
    cohort = generate_player_profiles(
        bundle,
        config=ProfileGenerationConfig(smoothing_k_minutes=450.0, min_cohort_size=1),
        require_real_data=False,
    )
    return select_player_profile(cohort, "t1_10")


def _make_profile(
    player_id: str,
    role: PlayerRole,
    *,
    technical: dict[str, float | None] | None = None,
    physical: dict[str, float | None] | None = None,
    tactical: dict[str, float | None] | None = None,
    behaviour: dict[str, float | None] | None = None,
) -> PlayerProfile:
    base = _template_profile(role)
    return base.model_copy(
        update={
            "player_id": player_id,
            "canonical_role": role,
            "technical": {**base.technical, **(technical or {})},
            "physical": {**base.physical, **(physical or {})},
            "tactical": {**base.tactical, **(tactical or {})},
            "behaviour": {**base.behaviour, **(behaviour or {})},
        }
    )


def _make_observation(
    *,
    player_id: str = "p1",
    role: PlayerRole = PlayerRole.CAM,
    own_pos: Position2D = Position2D(x=85.0, y=34.0),
    has_ball: bool = True,
    home_score: int = 0,
    away_score: int = 0,
    stamina: float = 90.0,
    ball: ObservedBall | None = None,
    teammates: tuple[ObservedPlayer, ...] = (),
    opponents: tuple[ObservedPlayer, ...] = (),
    nearby_defenders: tuple[ObservedPlayer, ...] = (),
    passing_lanes: tuple[PassingLaneEstimate, ...] = (),
) -> AgentObservation:
    pitch = Pitch()
    attacking_goal = pitch.east_goal.center
    dx = attacking_goal.x - own_pos.x
    dy = attacking_goal.y - own_pos.y
    dist_goal = float(math.hypot(dx, dy))
    ang_goal = math.atan2(dy, dx)
    default_ball = ball or ObservedBall(
        position=own_pos,
        velocity=Velocity2D(),
        height=0.0,
        possession_state=(
            BallPossessionState.CONTROLLED if has_ball else BallPossessionState.FREE
        ),
        owner_id=player_id if has_ball else None,
        seen_tick=10,
    )
    return AgentObservation(
        player_id=player_id,
        team_id="home",
        role=role,
        tick=10,
        period=MatchPeriod.FIRST_HALF,
        play_phase=MatchPlayPhase.LIVE,
        match_minute=15,
        home_score=home_score,
        away_score=away_score,
        home_attacks_positive_x=True,
        attacks_positive_x=True,
        own_position=own_pos,
        own_velocity=Velocity2D(),
        facing_angle=ang_goal,
        stamina=stamina,
        has_ball=has_ball,
        is_restart_taker=False,
        own_goal_position=pitch.west_goal.center,
        attacking_goal_position=attacking_goal,
        distance_to_goal_m=dist_goal,
        angle_to_goal_rad=ang_goal,
        ball=default_ball,
        teammates=teammates,
        opponents=opponents,
        nearby_defenders=nearby_defenders,
        passing_lanes=passing_lanes,
    )


def test_conditioning_vector_separates_sourced_and_defaulted_fields() -> None:
    default_cond = extract_conditioning_vector(None, PlayerRole.CM)
    assert isinstance(default_cond, PlayerConditioningVector)
    assert default_cond.sourced_fields == ()
    assert len(default_cond.defaulted_fields) == 20

    partial = _make_profile(
        "partial_1",
        PlayerRole.CAM,
        technical={"passing": 0.91, "finishing": None},
        physical={"pace": None},
        behaviour={"dribble_tendency": 0.83},
    )
    cond = extract_conditioning_vector(partial, PlayerRole.CAM)
    assert abs(cond.passing - 0.91) < 1e-9
    assert abs(cond.dribble_tendency - 0.83) < 1e-9
    assert "passing" in cond.sourced_fields
    assert "dribble_tendency" in cond.sourced_fields
    assert "finishing" in cond.defaulted_fields
    assert "pace" in cond.defaulted_fields


def test_shooter_vs_playmaker_profiles_produce_distinct_decisions_in_same_state() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    obs = _make_observation(
        role=PlayerRole.CAM,
        own_pos=Position2D(x=85.0, y=34.0),  # 20m from goal
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_9",
                target_position=Position2D(x=95.0, y=28.0),
                distance_m=11.66,
                interception_risk=0.10,
            ),
        ),
    )
    shooter = _make_profile(
        "shooter",
        PlayerRole.CAM,
        technical={"finishing": 0.93, "passing": 0.42, "playmaking": 0.38},
        behaviour={
            "shooting_tendency": 0.94,
            "risk_preference": 0.82,
            "forward_pass_tendency": 0.40,
        },
    )
    playmaker = _make_profile(
        "playmaker",
        PlayerRole.CAM,
        technical={"finishing": 0.35, "passing": 0.95, "playmaking": 0.94},
        behaviour={
            "shooting_tendency": 0.25,
            "forward_pass_tendency": 0.92,
            "safe_pass_tendency": 0.72,
        },
    )

    instr = TeamInstruction()
    act_shoot = UtilityPolicy(pitch, physics, profile=shooter).select_action(
        obs, instr, AgentMemory()
    )
    act_pass = UtilityPolicy(pitch, physics, profile=playmaker).select_action(
        obs, instr, AgentMemory()
    )

    assert isinstance(act_shoot, ShootAction)
    assert isinstance(act_pass, PassAction)
    assert act_pass.target_player_id == "home_9"

    # Explicit weight overrides alter behavior predictably without changing profile.
    pass_heavy_weights = UtilityWeightsConfig(pass_base=1.6, shoot_base=-0.4)
    assert isinstance(
        UtilityPolicy(pitch, physics, profile=shooter, weights=pass_heavy_weights).select_action(
            obs, instr, AgentMemory()
        ),
        PassAction,
    )


def test_dribbler_vs_safe_passer_profiles_differ_in_open_midfield() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    obs = _make_observation(
        role=PlayerRole.CM,
        own_pos=Position2D(x=63.0, y=34.0),  # 42m from goal
        nearby_defenders=(
            ObservedPlayer(
                player_id="opp_6",
                team_id="away",
                role=PlayerRole.CDM,
                position=Position2D(x=56.0, y=34.0),  # behind carrier
                velocity=Velocity2D(),
                distance_m=7.0,
                seen_tick=10,
            ),
        ),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_8",
                target_position=Position2D(x=64.0, y=46.0),
                distance_m=12.04,
                interception_risk=0.08,
            ),
        ),
    )
    dribbler = _make_profile(
        "dribbler",
        PlayerRole.CM,
        technical={"dribbling": 0.95, "passing": 0.45, "playmaking": 0.42},
        physical={"pace": 0.90},
        behaviour={"dribble_tendency": 0.95, "safe_pass_tendency": 0.25},
    )
    safe_passer = _make_profile(
        "safe_passer",
        PlayerRole.CM,
        technical={"dribbling": 0.40, "passing": 0.90, "playmaking": 0.85},
        behaviour={
            "dribble_tendency": 0.20,
            "safe_pass_tendency": 0.94,
            "ball_retention_tendency": 0.92,
        },
    )

    instr = TeamInstruction()
    dribble_act = UtilityPolicy(pitch, physics, profile=dribbler).select_action(
        obs, instr, AgentMemory()
    )
    pass_act = UtilityPolicy(pitch, physics, profile=safe_passer).select_action(
        obs, instr, AgentMemory()
    )

    assert isinstance(dribble_act, DribbleAction)
    assert isinstance(pass_act, PassAction)


def test_role_constraints_for_gk_cb_and_clearance_under_pressure() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    instr = TeamInstruction()

    gk_obs = _make_observation(
        player_id="home_1",
        role=PlayerRole.GK,
        own_pos=Position2D(x=5.0, y=34.0),
        has_ball=False,
        ball=ObservedBall(
            position=Position2D(x=24.0, y=30.0),
            velocity=Velocity2D(),
            height=0.0,
            possession_state=BallPossessionState.FREE,
            seen_tick=10,
        ),
    )
    assert isinstance(
        UtilityPolicy(pitch, physics).select_action(gk_obs, instr, AgentMemory()),
        GoalkeeperAction,
    )

    # Identical unconditioned observation at 22m with an easy pass: ST shoots, CB passes.
    shot_or_pass_base = dict(
        own_pos=Position2D(x=83.0, y=34.0),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_8",
                target_position=Position2D(x=87.0, y=24.0),
                distance_m=10.77,
                interception_risk=0.10,
            ),
        ),
    )
    st_obs = _make_observation(player_id="home_9", role=PlayerRole.ST, **shot_or_pass_base)
    cb_obs = _make_observation(player_id="home_4", role=PlayerRole.CB, **shot_or_pass_base)
    assert isinstance(
        UtilityPolicy(pitch, physics).select_action(st_obs, instr, AgentMemory()),
        ShootAction,
    )
    assert isinstance(
        UtilityPolicy(pitch, physics).select_action(cb_obs, instr, AgentMemory()),
        PassAction,
    )

    # Heavy close pressure deep in own third triggers ClearAction for risk-averse defender.
    pressured_cb_obs = _make_observation(
        player_id="home_4",
        role=PlayerRole.CB,
        own_pos=Position2D(x=14.0, y=32.0),
        nearby_defenders=(
            ObservedPlayer(
                player_id="away_9",
                team_id="away",
                role=PlayerRole.ST,
                position=Position2D(x=15.6, y=32.2),
                velocity=Velocity2D(),
                distance_m=1.61,
                seen_tick=10,
            ),
        ),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_5",
                target_position=Position2D(x=13.0, y=22.0),
                distance_m=10.05,
                interception_risk=0.65,
            ),
        ),
    )
    cautious_cb = _make_profile(
        "home_4",
        PlayerRole.CB,
        behaviour={"risk_preference": 0.15, "safe_pass_tendency": 0.40},
    )
    clear_act = UtilityPolicy(pitch, physics, profile=cautious_cb).select_action(
        pressured_cb_obs, instr, AgentMemory()
    )
    assert isinstance(clear_act, ClearAction)


def test_defensive_decisions_and_configurable_weights_and_tactics() -> None:
    pitch = Pitch()
    physics = PhysicsConfig()
    instr = TeamInstruction()

    opp_close = ObservedPlayer(
        player_id="away_10",
        team_id="away",
        role=PlayerRole.CAM,
        position=Position2D(x=51.5, y=34.0),
        velocity=Velocity2D(),
        distance_m=1.5,
        seen_tick=10,
    )
    tackle_obs = _make_observation(
        role=PlayerRole.CDM,
        own_pos=Position2D(x=50.0, y=34.0),
        has_ball=False,
        ball=ObservedBall(
            position=Position2D(x=51.5, y=34.0),
            velocity=Velocity2D(),
            height=0.0,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="away_10",
            seen_tick=10,
        ),
        opponents=(opp_close,),
    )
    tackle_act = UtilityPolicy(pitch, physics).select_action(
        tackle_obs, instr, AgentMemory()
    )
    assert isinstance(tackle_act, TackleAction)
    assert tackle_act.target_player_id == "away_10"

    # At 9m from carrier without explicit PRESSER role, high-presser presses while shape-holder moves.
    opp_mid = opp_close.model_copy(
        update={"position": Position2D(x=59.0, y=34.0), "distance_m": 9.0}
    )
    mid_def_obs = _make_observation(
        role=PlayerRole.CM,
        own_pos=Position2D(x=50.0, y=34.0),
        has_ball=False,
        stamina=95.0,
        ball=ObservedBall(
            position=Position2D(x=59.0, y=34.0),
            velocity=Velocity2D(),
            height=0.0,
            possession_state=BallPossessionState.CONTROLLED,
            owner_id="away_10",
            seen_tick=10,
        ),
        opponents=(opp_mid,),
    )
    high_presser = _make_profile(
        "presser",
        PlayerRole.CM,
        tactical={"pressing_tendency": 0.95, "defensive_awareness": 0.35},
    )
    shape_holder = _make_profile(
        "holder",
        PlayerRole.CM,
        tactical={"pressing_tendency": 0.12, "defensive_awareness": 0.92},
    )
    assert isinstance(
        UtilityPolicy(pitch, physics, profile=high_presser).select_action(
            mid_def_obs, instr, AgentMemory()
        ),
        PressAction,
    )
    assert isinstance(
        UtilityPolicy(pitch, physics, profile=shape_holder).select_action(
            mid_def_obs, instr, AgentMemory()
        ),
        MoveAction,
    )

    # Loose ball nearby triggers InterceptAction.
    loose_obs = _make_observation(
        role=PlayerRole.CM,
        own_pos=Position2D(x=50.0, y=34.0),
        has_ball=False,
        ball=ObservedBall(
            position=Position2D(x=54.0, y=34.0),
            velocity=Velocity2D(vx=1.0, vy=0.0),
            height=0.0,
            possession_state=BallPossessionState.FREE,
            seen_tick=10,
        ),
    )
    assert isinstance(
        UtilityPolicy(pitch, physics).select_action(loose_obs, instr, AgentMemory()),
        InterceptAction,
    )

    # BuildUpStyle and configurable UtilityWeightsConfig alter utilities predictably.
    direct_instr = TeamInstruction(build_up=BuildUpStyle.DIRECT)
    pass_obs = _make_observation(
        own_pos=Position2D(x=75.0, y=34.0),
        passing_lanes=(
            PassingLaneEstimate(
                teammate_id="home_9",
                target_position=Position2D(x=93.0, y=34.0),
                distance_m=18.0,
                interception_risk=0.15,
            ),
        ),
    )
    direct_scores = UtilityPolicy(pitch, physics).score_candidates(
        pass_obs, direct_instr, AgentMemory()
    )
    bal_scores = UtilityPolicy(pitch, physics).score_candidates(
        pass_obs, instr, AgentMemory()
    )
    direct_pass = next(c for c in direct_scores if isinstance(c.action, PassAction))
    bal_pass = next(c for c in bal_scores if isinstance(c.action, PassAction))
    assert direct_pass.utility > bal_pass.utility

    # Leading late in midfield with high ball retention prefers HoldAction when no forward lane exists.
    retention_mid = _make_profile(
        "retainer",
        PlayerRole.CM,
        behaviour={"ball_retention_tendency": 0.96, "dribble_tendency": 0.12},
        technical={"dribbling": 0.30},
    )
    hold_obs = _make_observation(
        role=PlayerRole.CM,
        own_pos=Position2D(x=50.0, y=34.0),
        home_score=2,
        away_score=1,
        passing_lanes=(),
    )
    hold_scores = UtilityPolicy(pitch, physics, profile=retention_mid).score_candidates(
        hold_obs, instr, AgentMemory()
    )
    top_hold = max(hold_scores, key=lambda c: c.utility)
    assert top_hold.action.action_type.value == "hold"
    assert abs(top_hold.utility - sum(top_hold.factors.values())) < 1e-9

    with pytest.raises(ValidationError):
        UtilityWeightsConfig(shoot_max_range_m=0.0)


def test_profile_aware_tactical_controllers_select_presser_and_shift_anchors() -> None:
    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    base_world = create_kickoff_world_state(
        match_id="tactic_profile_test",
        players=players,
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
    )
    # Give away CM the ball and put two equidistant home players with identical stamina/speed.
    away_owner = next(p for p in players if p.team_id == "away" and p.role == PlayerRole.CM)
    home_list = [p for p in players if p.team_id == "home"]
    p_low = home_list[9]
    p_high = home_list[10]
    ball_pos = away_owner.position
    modified_players = []
    for p in players:
        if p.player_id == p_low.player_id:
            modified_players.append(
                p.model_copy(
                    update={
                        "x": ball_pos.x - 8.0,
                        "y": ball_pos.y,
                        "stamina": 90.0,
                        "movement_constraints": MovementConstraints(max_speed_mps=8.0),
                    }
                )
            )
        elif p.player_id == p_high.player_id:
            modified_players.append(
                p.model_copy(
                    update={
                        "x": ball_pos.x - 8.3,
                        "y": ball_pos.y,
                        "stamina": 90.0,
                        "movement_constraints": MovementConstraints(max_speed_mps=8.0),
                    }
                )
            )
        else:
            modified_players.append(p)
    live_world = base_world.model_copy(
        update={
            "play_phase": MatchPlayPhase.LIVE,
            "players": tuple(modified_players),
            "ball": BallState(
                x=ball_pos.x,
                y=ball_pos.y,
                possession_state=BallPossessionState.CONTROLLED,
                owner_id=away_owner.player_id,
            ),
        }
    )

    home_team = live_world.players_for_team("home")
    baseline_presser = select_presser_by_arrival_time(home_team, ball_pos)
    assert baseline_presser is not None and baseline_presser.player_id == p_low.player_id

    profiles = {
        p_low.player_id: _make_profile(
            p_low.player_id,
            p_low.role,
            tactical={"pressing_tendency": 0.10, "defensive_awareness": 0.20},
        ),
        p_high.player_id: _make_profile(
            p_high.player_id,
            p_high.role,
            tactical={"pressing_tendency": 0.96, "defensive_awareness": 0.85},
        ),
    }
    profile_presser = select_presser_by_arrival_time(
        home_team, ball_pos, player_profiles=profiles
    )
    assert profile_presser is not None and profile_presser.player_id == p_high.player_id

    roles_none = assign_team_role_instructions(
        live_world, "home", FormationName.FOUR_THREE_THREE, 0.5, 0.65, 0.6, pitch
    )
    roles_prof = assign_team_role_instructions(
        live_world,
        "home",
        FormationName.FOUR_THREE_THREE,
        0.5,
        0.65,
        0.6,
        pitch,
        player_profiles=profiles,
    )
    assert roles_none[p_low.player_id].assignment == RoleAssignmentKind.PRESSER
    assert roles_prof[p_high.player_id].assignment == RoleAssignmentKind.PRESSER


def test_utility_engine_determinism_and_real_bundesliga_profile_integration() -> None:
    config = SimulationConfig()
    pitch = Pitch(config=config.pitch)
    players = create_twenty_two_players("home", "away", pitch=pitch)
    initial_world = create_kickoff_world_state(
        match_id="utility_determinism",
        players=players,
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
    )

    home_profiles: dict[str, PlayerProfile] = {
        p.player_id: _make_profile(
            p.player_id,
            p.role,
            technical={"passing": 0.78, "finishing": 0.82 if p.role == PlayerRole.ST else 0.45},
            tactical={"pressing_tendency": 0.75},
        )
        for p in players
        if p.team_id == "home"
    }

    real_profiles_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    if real_profiles_path.exists():
        real_cohort = load_player_profiles(real_profiles_path)
        wirtz = select_player_profile(real_cohort, "40724")
        home_mid = next(p for p in players if p.team_id == "home" and p.role == PlayerRole.CM)
        home_profiles[home_mid.player_id] = wirtz.model_copy(
            update={"player_id": home_mid.player_id, "canonical_role": home_mid.role}
        )

    def _run(ordered_players) -> object:
        agents = create_utility_agents(
            ordered_players, pitch=pitch, profiles=home_profiles, physics=config.physics
        )
        controllers = create_team_controllers(
            "home", "away", config=config, pitch=pitch, home_profiles=home_profiles
        )
        engine = SimulationEngine(
            initial_world=initial_world,
            agents=agents,
            config=config,
            pitch=pitch,
            controllers=controllers,
        )
        for _ in range(30):
            res = engine.step()
        return res.world

    w1 = _run(players)
    w2 = _run(tuple(reversed(players)))
    assert w1 == w2
