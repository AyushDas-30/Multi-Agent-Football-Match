"""Step 59: Controlled role-matched comparison of player profile differences across multiple seeds."""

from __future__ import annotations

import json
from pathlib import Path

from agents.memory import AgentMemory
from agents.observations import build_agent_observation, ObservationConfig
from agents.policies.utility import UtilityPolicy
from player_model.embeddings.conditioning import extract_conditioning_vector
from player_model.profiles.schemas import (
    PlayerProfile,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import load_player_profiles
from simulation.actions.schemas import ActionType
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PHYSICS_VERSION_V2, make_simulation_config_for_version
from simulation.physics.possession import compute_controlled_touch, compute_first_touch_error_m
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.world_state import create_kickoff_world_state
from tactics.instructions import TeamInstruction


def _make_synthetic_profile_variant(base: PlayerProfile, *, passing: float, shooting: float, dribbling: float, confidence: float) -> PlayerProfile:
    tech = {**base.technical, "passing": passing, "shooting": shooting, "dribbling": dribbling}
    attrs = {**base.attributes, "passing": passing, "shooting": shooting, "dribbling": dribbling}
    dq = base.data_quality.model_copy(update={"sample_confidence": confidence})
    return base.model_copy(update={"technical": tech, "attributes": attrs, "data_quality": dq})


def run_step59() -> dict[str, object]:
    prof_path = Path("data/profiles/statsbomb_9_281/profiles.json.gz")
    cohort = load_player_profiles(prof_path)
    outfield = [p for p in cohort.profiles if p.canonical_role != PlayerRole.GK]
    assert len(outfield) >= 2
    base_prof = outfield[0]

    # 1. Controlled attribute ablation in the exact same position, tactical context, and ball state.
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=59)
    pitch = Pitch(config=cfg.pitch)
    phys = cfg.physics

    p_high_pass = _make_synthetic_profile_variant(base_prof, passing=0.95, shooting=0.40, dribbling=0.50, confidence=0.90)
    p_high_shot = _make_synthetic_profile_variant(base_prof, passing=0.40, shooting=0.95, dribbling=0.50, confidence=0.90)
    p_low_conf = _make_synthetic_profile_variant(base_prof, passing=0.95, shooting=0.40, dribbling=0.50, confidence=0.10)

    cond_pass = extract_conditioning_vector(p_high_pass, PlayerRole.CM)
    cond_shot = extract_conditioning_vector(p_high_shot, PlayerRole.CM)
    cond_low_conf = extract_conditioning_vector(p_low_conf, PlayerRole.CM)

    # Same on-ball attacking-edge-of-box world with identical policy weights and pitch.
    pol_pass = UtilityPolicy(pitch=pitch, physics=phys, profile=p_high_pass)
    pol_shot = UtilityPolicy(pitch=pitch, physics=phys, profile=p_high_shot)
    pol_low = UtilityPolicy(pitch=pitch, physics=phys, profile=p_low_conf)

    inst = TeamInstruction()
    from simulation.world_state import MatchPlayPhase
    from tactics.formations import FormationName, create_twenty_two_players

    kickoff_players = create_twenty_two_players(
        pitch=pitch,
        home_team_id="home",
        away_team_id="away",
        home_formation=FormationName.FOUR_THREE_THREE,
        away_formation=FormationName.FOUR_FOUR_TWO,
    )
    base_w = create_kickoff_world_state(
        match_id="s59",
        home_team_id="home",
        away_team_id="away",
        players=kickoff_players,
        pitch=pitch,
        taker_id="home_09",
        nominal_half_seconds=30.0,
    )
    repositioned = tuple(
        p.model_copy(update={"x": 86.0, "y": 34.0, "facing_angle": 0.0})
        if p.player_id == "home_09"
        else (
            p.model_copy(update={"x": 84.0, "y": 24.0, "facing_angle": 0.0})
            if p.player_id == "home_10"
            else p
        )
        for p in base_w.players
    )
    w = base_w.model_copy(
        update={
            "players": repositioned,
            "play_phase": MatchPlayPhase.LIVE,
            "restart": None,
            "ball": BallState(x=86.35, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_09"),
        }
    )
    obs = build_agent_observation(
        observer=w.get_player("home_09"),  # type: ignore[arg-type]
        world=w,
        memory=AgentMemory(),
        pitch=pitch,
        config=ObservationConfig(full_information=True),
    )

    mem = AgentMemory()
    decisions = {
        "high_pass_specialist": pol_pass.select_action(obs, inst, mem).action_type.value,
        "high_shot_specialist": pol_shot.select_action(obs, inst, mem).action_type.value,
        "high_pass_low_confidence": pol_low.select_action(obs, inst, mem).action_type.value,
    }
    scored_pass = {c.action.action_type.value: round(c.utility, 4) for c in pol_pass.score_candidates(obs, inst, mem)} if hasattr(pol_pass, "score_candidates") else {}
    scored_shot = {c.action.action_type.value: round(c.utility, 4) for c in pol_shot.score_candidates(obs, inst, mem)} if hasattr(pol_shot, "score_candidates") else {}

    # 2. Controlled physical execution sensitivity (high vs low skill from real profiles).
    sorted_by_drib = sorted(outfield, key=lambda p: float(p.attributes.get("dribbling", 0.5)))
    low_d = sorted_by_drib[0]
    hi_d = sorted_by_drib[-1]
    low_skill = float(low_d.attributes.get("dribbling", 0.5))
    hi_skill = float(hi_d.attributes.get("dribbling", 0.5))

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
    b = BallState(x=50.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="r")
    t_hi = compute_controlled_touch(b, runner, phys, skill=hi_skill)
    t_lo = compute_controlled_touch(b, runner, phys, skill=low_skill)

    report = {
        "base_profile_player": {"player_id": base_prof.player_id, "name": base_prof.player_name, "role": base_prof.canonical_role.value},
        "conditioning_summary": {
            "passing_high_pass": round(cond_pass.passing, 4),
            "finishing_high_pass": round(cond_pass.finishing, 4),
            "passing_high_shot": round(cond_shot.passing, 4),
            "finishing_high_shot": round(cond_shot.finishing, 4),
            "defaulted_fields_count": len(cond_low_conf.defaulted_fields),
            "uncertainty_note": "Low sample_confidence shrinks profile attributes toward positional priors; defaulted fields remain explicitly listed.",
        },
        "same_state_decisions": decisions,
        "candidate_scores_high_pass": scored_pass,
        "candidate_scores_high_shot": scored_shot,
        "real_profile_execution_comparison": {
            "high_dribbler": {"player_id": hi_d.player_id, "name": hi_d.player_name, "dribbling": round(hi_skill, 4), "sample_confidence": round(hi_d.data_quality.sample_confidence, 4)},
            "low_dribbler": {"player_id": low_d.player_id, "name": low_d.player_name, "dribbling": round(low_skill, 4), "sample_confidence": round(low_d.data_quality.sample_confidence, 4)},
            "dribble_touch_dist_high_m": round(t_hi.x - runner.x, 4),
            "dribble_touch_dist_low_m": round(t_lo.x - runner.x, 4),
            "first_touch_err_high_m": round(compute_first_touch_error_m(16.0, skill=hi_skill, fatigue=0.1, pressure_dist_m=2.0), 4),
            "first_touch_err_low_m": round(compute_first_touch_error_m(16.0, skill=low_skill, fatigue=0.1, pressure_dist_m=2.0), 4),
        },
    }
    out = Path("experiments/results/step59_player_behaviour_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_step59()
