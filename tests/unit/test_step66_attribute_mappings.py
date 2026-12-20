"""Regression tests for Step 66: canonical attribute mappings and sensitivity across all categories."""

from __future__ import annotations

import pytest

from agents.memory import AgentMemory
from agents.observations import ObservationConfig, build_agent_observation
from agents.policies.utility import UtilityPolicy
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.profiles.evidence import build_profile_with_evidence
from player_model.profiles.schemas import PlayerProfile, ProfileDataQuality
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PHYSICS_VERSION_V2, make_simulation_config_for_version
from simulation.coordinates import distance_2d
from simulation.physics.possession import compute_controlled_touch, compute_first_touch_error_m
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.world_state import MatchPlayPhase, create_kickoff_world_state
from tactics.formations import FormationName, create_twenty_two_players
from tactics.instructions import TeamInstruction


def _profile(
    *,
    role: PlayerRole = PlayerRole.CM,
    technical: dict[str, float | None] | None = None,
    defensive: dict[str, float | None] | None = None,
    physical: dict[str, float | None] | None = None,
    goalkeeping: dict[str, float | None] | None = None,
) -> PlayerProfile:
    prov = DataProvenance(
        provider="unit_test",
        source_url_or_id="step66",
        retrieval_date="2026-12-20",
        competition="Test",
        season="2026/2027",
        data_version="1.0",
        license_reference="test",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id="p66",
        team_id="t1",
        competition="Test",
        season="2026/2027",
        minutes_played=900.0,
        appearances=10,
        starts=10,
    )
    from player_model.features.per90 import compute_player_feature_row
    from player_model.ingestion.schemas import PlayerIdentityRecord

    ident = PlayerIdentityRecord(
        player_id="p66",
        player_name="Test Player",
        team_id="t1",
        team_name="Test FC",
        competition="Test",
        season="2026/2027",
        primary_position=role.value.upper(),
        canonical_role=role,
    )
    prof = PlayerProfile(
        player_id="p66",
        player_name="Test Player",
        team_id="t1",
        team_name="Test FC",
        season="2026/2027",
        competition="Test",
        position=role.value.upper(),
        canonical_role=role,
        primary_position=role.value.upper(),
        minutes_played=900.0,
        raw_statistics=raw,
        feature_row=compute_player_feature_row(ident, raw),
        technical=technical or {},
        defensive=defensive or {},
        physical=physical or {},
        goalkeeping=goalkeeping or {},
        data_quality=ProfileDataQuality(
            sample_confidence=0.67,
            minutes_played=900.0,
            smoothing_k_minutes=450.0,
            is_synthetic_test_fixture=True,
        ),
        source_references=prov,
    )
    return build_profile_with_evidence(prof)


def _attacking_obs(pitch: Pitch, *, on_ball: bool = True):
    players = create_twenty_two_players(
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    base = create_kickoff_world_state(
        match_id="s66",
        home_team_id="home",
        away_team_id="away",
        players=players,
        pitch=pitch,
        taker_id="home_09",
        nominal_half_seconds=30.0,
    )
    moved = tuple(
        p.model_copy(update={"x": 85.0, "y": 34.0, "facing_angle": 0.0})
        if p.player_id == "home_09"
        else (
            p.model_copy(update={"x": 82.0, "y": 24.0, "facing_angle": 0.0})
            if p.player_id == "home_10"
            else (
                p.model_copy(update={"x": 86.2, "y": 34.0, "facing_angle": 3.14159})
                if p.player_id == "away_04"
                else p
            )
        )
        for p in base.players
    )
    owner = "home_09" if on_ball else "away_04"
    bx = 85.35 if on_ball else 85.85
    w = base.model_copy(
        update={
            "players": moved,
            "play_phase": MatchPlayPhase.LIVE,
            "restart": None,
            "ball": BallState(x=bx, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id=owner),
        }
    )
    return build_agent_observation(
        observer=w.get_player("home_09"),  # type: ignore[arg-type]
        world=w,
        memory=AgentMemory(),
        pitch=pitch,
        config=ObservationConfig(full_information=True),
    )


def _best_utility(pol: UtilityPolicy, obs, action_name: str) -> float:
    mem = AgentMemory()
    matches = [c.utility for c in pol.score_candidates(obs, TeamInstruction(), mem) if c.action.action_type.value == action_name]
    assert matches, f"No candidate found for {action_name}"
    return max(matches)


def test_step66_shooting_finishing_alias_and_defensive_mapping() -> None:
    # Step 59 regression: setting technical["shooting"] populates cond.finishing when "finishing" is absent.
    c_low = extract_conditioning_vector(_profile(technical={"shooting": 0.30}), PlayerRole.CM)
    c_hi = extract_conditioning_vector(_profile(technical={"shooting": 0.95}), PlayerRole.CM)
    assert c_low.finishing == pytest.approx(0.30)
    assert c_hi.finishing == pytest.approx(0.95)
    assert "finishing" in c_hi.sourced_fields and "finishing" not in c_hi.defaulted_fields

    # Canonical "finishing" wins over "shooting" alias when both are set.
    c_both = extract_conditioning_vector(_profile(technical={"finishing": 0.80, "shooting": 0.25}), PlayerRole.CM)
    assert c_both.finishing == pytest.approx(0.80)

    # profile.defensive and technical["defending"] propagate cleanly while missing fields stay defaulted.
    c_def = extract_conditioning_vector(
        _profile(defensive={"tackling": 0.88, "interception": 0.77}, physical={"stamina_proxy": 0.91}),
        PlayerRole.CB,
    )
    assert c_def.tackling == pytest.approx(0.88)
    assert c_def.interception == pytest.approx(0.77)
    assert c_def.stamina_rating == pytest.approx(0.91)
    assert "tackling" in c_def.sourced_fields
    assert "crossing" in c_def.defaulted_fields and "crossing" not in c_def.sourced_fields

    # Goalkeeper evidence remains distinct from outfield defaults (blended at sample_confidence).
    gk_prof = _profile(role=PlayerRole.GK, goalkeeping={"shot_stopping": 0.91})
    assert gk_prof.goalkeeping["shot_stopping"] == pytest.approx(0.91)
    assert gk_prof.rating_evidence["goalkeeping"].rating > 0.70
    assert gk_prof.rating_evidence["goalkeeping"].is_estimate is True
    assert "no_gk_psxg_save_feed" in gk_prof.rating_evidence["goalkeeping"].notes


def test_step66_all_categories_shift_intended_decisions_and_execution() -> None:
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=66)
    pitch = Pitch(config=cfg.pitch)
    obs_on = _attacking_obs(pitch, on_ball=True)
    obs_off = _attacking_obs(pitch, on_ball=False)

    # Passing, finishing (via shooting alias!), dribbling, pace -> utility increases strictly.
    assert _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"passing": 0.95})), obs_on, "pass") > _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"passing": 0.30})), obs_on, "pass")
    assert _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"shooting": 0.95})), obs_on, "shoot") > _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"shooting": 0.30})), obs_on, "shoot")
    assert _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"dribbling": 0.95})), obs_on, "dribble") > _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(technical={"dribbling": 0.30})), obs_on, "dribble")
    assert _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(physical={"pace": 0.95})), obs_on, "dribble") > _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(physical={"pace": 0.30})), obs_on, "dribble")

    # Tackling off-ball utility increases strictly.
    t_hi = _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(defensive={"tackling": 0.95})), obs_off, "tackle")
    t_lo = _best_utility(UtilityPolicy(pitch, cfg.physics, _profile(defensive={"tackling": 0.30})), obs_off, "tackle")
    assert t_hi > t_lo

    # Physical execution sensitivity (v2 controlled touch + first-touch error).
    runner = PlayerState(
        player_id="r",
        team_id="home",
        role=PlayerRole.CM,
        x=50.0,
        y=34.0,
        vx=6.0,
        facing_angle=0.0,
        stamina=85.0,
        movement_constraints=MovementConstraints(),
    )
    ball = BallState(x=50.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="r")
    assert distance_2d(compute_controlled_touch(ball, runner, cfg.physics, skill=0.95).position, runner.position) < distance_2d(compute_controlled_touch(ball, runner, cfg.physics, skill=0.30).position, runner.position)
    assert compute_first_touch_error_m(16.0, skill=0.95, fatigue=0.1, pressure_dist_m=2.0) < compute_first_touch_error_m(16.0, skill=0.30, fatigue=0.1, pressure_dist_m=2.0)
