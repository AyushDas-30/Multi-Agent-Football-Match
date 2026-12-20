"""Step 69: Controlled goalkeeper/defensive scenarios and multi-seed match evaluation."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from agents.memory import AgentMemory
from agents.observations import ObservationConfig, build_agent_observation
from agents.policies.goalkeeper import SimpleGoalkeeperPolicy
from player_model.features.per90 import compute_player_feature_row
from player_model.ingestion.schemas import (
    DataProvenance,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.profiles.schemas import PlayerProfile, ProfileDataQuality
from simulation.actions.schemas import GoalkeeperAction
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import (
    PHYSICS_VERSION_V2,
    PHYSICS_VERSION_V2_1,
    make_simulation_config_for_version,
)
from simulation.coordinates import Position2D, distance_2d
from simulation.pitch import Pitch
from simulation.player_state import PlayerRole, PlayerState
from simulation.run_match import run_headless_match
from simulation.world_state import MatchClockState, MatchPeriod, MatchPlayPhase, WorldState
from tactics.formations import FormationName
from tactics.instructions import BuildUpStyle, TeamInstruction
from tactics.roles import assign_team_role_instructions


def _make_gk_profile(pid: str, pace: float, awareness: float, passing: float) -> PlayerProfile:
    prov = DataProvenance(
        provider="step69_synthetic",
        source_url_or_id="step69",
        retrieval_date="2026-12-20",
        competition="Test",
        season="2026/2027",
        data_version="1.0",
        license_reference="test",
        is_synthetic_test_fixture=True,
    )
    raw = RawSeasonStatsRecord(
        player_id=pid,
        team_id="home",
        competition="Test",
        season="2026/2027",
        minutes_played=900.0,
        appearances=10,
        starts=10,
    )
    ident = PlayerIdentityRecord(
        player_id=pid,
        player_name=pid,
        team_id="home",
        team_name="Home FC",
        competition="Test",
        season="2026/2027",
        primary_position="GK",
        canonical_role=PlayerRole.GK,
    )
    return PlayerProfile(
        player_id=pid,
        player_name=pid,
        team_id="home",
        team_name="Home FC",
        season="2026/2027",
        competition="Test",
        position="GK",
        canonical_role=PlayerRole.GK,
        primary_position="GK",
        minutes_played=900.0,
        raw_statistics=raw,
        feature_row=compute_player_feature_row(ident, raw),
        technical={"passing": passing},
        defensive={"defensive_awareness": awareness},
        physical={"pace": pace},
        data_quality=ProfileDataQuality(
            sample_confidence=0.67,
            minutes_played=900.0,
            smoothing_k_minutes=450.0,
            is_synthetic_test_fixture=True,
        ),
        source_references=prov,
    )


def _world(players: tuple[PlayerState, ...], ball: BallState) -> WorldState:
    return WorldState(
        match_id="s69",
        tick=40,
        simulation_time_seconds=2.0,
        clock=MatchClockState(period=MatchPeriod.FIRST_HALF, period_elapsed_seconds=2.0),
        play_phase=MatchPlayPhase.LIVE,
        home_team_id="home",
        away_team_id="away",
        ball=ball,
        players=players,
    )


def _controlled_gk_scenarios() -> dict[str, object]:
    pitch = Pitch()
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2_1, seed=69)
    obs_cfg = ObservationConfig(full_information=True)
    gk = PlayerState(player_id="home_gk", team_id="home", role=PlayerRole.GK, x=2.0, y=34.0)
    cb_close = PlayerState(player_id="home_cb", team_id="home", role=PlayerRole.CB, x=18.0, y=42.0)
    st_far = PlayerState(player_id="home_st", team_id="home", role=PlayerRole.ST, x=52.0, y=28.0)
    opp_far = PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=68.0, y=34.0)
    opp_1v1 = PlayerState(player_id="away_9", team_id="away", role=PlayerRole.ST, x=15.0, y=36.0)

    def _ask(pol: SimpleGoalkeeperPolicy, w: WorldState, instr: TeamInstruction) -> GoalkeeperAction:
        obs = build_agent_observation(w.players[0], w, AgentMemory(), pitch, obs_cfg)
        act = pol.decide_from_observation(obs, instr, pitch, cfg.physics)
        assert isinstance(act, GoalkeeperAction)
        return act

    low_pol = SimpleGoalkeeperPolicy(_make_gk_profile("home_gk", pace=0.30, awareness=0.30, passing=0.35))
    sweeper_pol = SimpleGoalkeeperPolicy(_make_gk_profile("home_gk", pace=0.90, awareness=0.90, passing=0.85))
    far_ball = BallState(x=68.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_9")
    w_far = _world((gk, cb_close, st_far, opp_far), far_ball)
    low_line_act = _ask(low_pol, w_far, TeamInstruction(defensive_line=0.25))
    high_line_act = _ask(sweeper_pol, w_far, TeamInstruction(defensive_line=0.85))

    w_1v1 = _world(
        (gk, cb_close.model_copy(update={"x": 30.0}), opp_1v1),
        BallState(x=15.0, y=36.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_9"),
    )
    act_1v1 = _ask(sweeper_pol, w_1v1, TeamInstruction(defensive_line=0.55))

    w_cross = _world(
        (gk.model_copy(update={"x": 2.5}), cb_close.model_copy(update={"x": 14.0}), opp_far.model_copy(update={"x": 11.0, "y": 38.0})),
        BallState(x=4.8, y=36.0, height=1.2, possession_state=BallPossessionState.IN_FLIGHT),
    )
    act_cross = _ask(sweeper_pol, w_cross, TeamInstruction())

    w_dist = _world(
        (gk, cb_close, st_far, opp_far.model_copy(update={"x": 62.0, "y": 40.0})),
        BallState(x=2.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="home_gk"),
    )
    dist_short = _ask(sweeper_pol, w_dist, TeamInstruction(build_up=BuildUpStyle.SHORT))
    dist_direct = _ask(sweeper_pol, w_dist, TeamInstruction(build_up=BuildUpStyle.DIRECT))

    w_shot_catch = _world(
        (gk.model_copy(update={"x": 2.5}), opp_1v1),
        BallState(x=4.5, y=34.0, vx=-18.0, height=1.0, possession_state=BallPossessionState.IN_FLIGHT),
    )
    w_shot_parry = _world(
        (gk.model_copy(update={"x": 2.5}), opp_1v1),
        BallState(x=4.5, y=34.5, vx=-30.0, height=1.0, possession_state=BallPossessionState.IN_FLIGHT),
    )
    act_catch = _ask(sweeper_pol, w_shot_catch, TeamInstruction())
    act_parry = _ask(sweeper_pol, w_shot_parry, TeamInstruction())

    return {
        "open_play_low_line_conservative_gk_x_m": round(low_line_act.target_position.x, 2) if low_line_act.target_position else None,
        "open_play_high_line_sweeper_gk_x_m": round(high_line_act.target_position.x, 2) if high_line_act.target_position else None,
        "one_on_one_gk_pos": act_1v1.target_position.model_dump() if act_1v1.target_position else None,
        "cross_six_yard_action": act_cross.kind.value,
        "distribution_short_target": dist_short.target_position.model_dump() if dist_short.target_position else None,
        "distribution_direct_target": dist_direct.target_position.model_dump() if dist_direct.target_position else None,
        "shot_18mps_action": act_catch.kind.value,
        "shot_30mps_action": act_parry.kind.value,
    }


def _controlled_defensive_scenarios() -> dict[str, object]:
    from tactics.formations import create_twenty_two_players

    pitch = Pitch()
    players = create_twenty_two_players("home", "away", pitch=pitch)
    att_ball = BallState(x=65.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09")
    def_ball = BallState(x=25.0, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="away_09")
    w_att = _world(players, att_ball)
    w_def = _world(players, def_ball)

    def _metrics(w: WorldState, line: float, comp: float) -> dict[str, float]:
        roles = assign_team_role_instructions(w, "home", FormationName.FOUR_THREE_THREE, line, 0.5, comp, pitch)
        def_xs = [roles[p.player_id].anchor_position.x for p in w.players_for_team("home") if p.role in {PlayerRole.CB, PlayerRole.LB, PlayerRole.RB}]
        out_ys = [roles[p.player_id].anchor_position.y for p in w.players_for_team("home") if p.role != PlayerRole.GK]
        gk_x = roles["home_00"].anchor_position.x
        return {
            "def_line_mean_x_m": round(sum(def_xs) / len(def_xs), 2),
            "team_width_m": round(max(out_ys) - min(out_ys), 2),
            "gk_anchor_x_m": round(gk_x, 2),
        }

    return {
        "low_line_0_25": _metrics(w_att, 0.25, 0.5),
        "high_line_0_80": _metrics(w_att, 0.80, 0.5),
        "low_compactness_0_20": _metrics(w_att, 0.5, 0.20),
        "high_compactness_0_90": _metrics(w_att, 0.5, 0.90),
        "turnover_recovery_ball_deep": _metrics(w_def, 0.5, 0.5),
        "turnover_ball_mid_opp": _metrics(w_att, 0.5, 0.5),
    }


def _match_eval(
    version: str,
    seed: int,
    home_f: FormationName,
    away_f: FormationName,
    home_instr: TeamInstruction,
    away_instr: TeamInstruction,
    max_ticks: int = 900,
) -> dict[str, object]:
    cfg = make_simulation_config_for_version(version, seed=seed)
    res = run_headless_match(
        config=cfg,
        seed=seed,
        home_formation=home_f,
        away_formation=away_f,
        home_instruction=home_instr,
        away_instruction=away_instr,
        max_ticks=max_ticks,
        nominal_half_seconds=45.0,
    )
    w = res.final_world
    ec = Counter(e.event_type.value for e in res.events)
    out: dict[str, object] = {
        "version": version,
        "seed": seed,
        "matchup": f"{home_f.value} vs {away_f.value}",
        "passes": res.summary.passes_attempted,
        "shots": res.summary.shots_attempted,
        "saves": ec["save"],
        "tackles": ec["tackle"],
        "clearances": ec["clearance"],
        "action_rejected": ec["action_rejected"],
    }
    gk_dists: list[float] = []
    widths: list[float] = []
    depths: list[float] = []
    for tid in ("home", "away"):
        goal_x = 0.0 if tid == "home" else 105.0
        gk = next(p for p in w.players if p.team_id == tid and p.role == PlayerRole.GK)
        outfield = [p for p in w.players if p.team_id == tid and p.role != PlayerRole.GK]
        gk_dists.append(distance_2d(gk.position, Position2D(x=goal_x, y=34.0)))
        widths.append(max(p.y for p in outfield) - min(p.y for p in outfield))
        depths.append(max(p.x for p in outfield) - min(p.x for p in outfield))
    out["mean_gk_dist_from_goal_m"] = round(sum(gk_dists) / 2.0, 2)
    out["mean_team_width_m"] = round(sum(widths) / 2.0, 2)
    out["mean_team_depth_m"] = round(sum(depths) / 2.0, 2)
    return out


def main() -> int:
    scenarios = (
        (
            581,
            FormationName.FOUR_THREE_THREE,
            FormationName.FOUR_FOUR_TWO,
            TeamInstruction(formation=FormationName.FOUR_THREE_THREE),
            TeamInstruction(formation=FormationName.FOUR_FOUR_TWO),
        ),
        (
            582,
            FormationName.FOUR_FOUR_TWO,
            FormationName.FOUR_THREE_THREE,
            TeamInstruction(formation=FormationName.FOUR_FOUR_TWO, defensive_line=0.80, defensive_compactness=0.80),
            TeamInstruction(formation=FormationName.FOUR_THREE_THREE, defensive_line=0.30, defensive_compactness=0.30),
        ),
        (
            583,
            FormationName.FOUR_THREE_THREE,
            FormationName.FOUR_THREE_THREE,
            TeamInstruction(formation=FormationName.FOUR_THREE_THREE, build_up=BuildUpStyle.SHORT, pressing_intensity=0.80),
            TeamInstruction(formation=FormationName.FOUR_THREE_THREE, build_up=BuildUpStyle.DIRECT, pressing_intensity=0.30),
        ),
        (
            584,
            FormationName.FOUR_FOUR_TWO,
            FormationName.FOUR_FOUR_TWO,
            TeamInstruction(formation=FormationName.FOUR_FOUR_TWO, defensive_line=0.25, build_up=BuildUpStyle.DIRECT),
            TeamInstruction(formation=FormationName.FOUR_FOUR_TWO, defensive_line=0.75, build_up=BuildUpStyle.SHORT),
        ),
    )
    v2 = [_match_eval(PHYSICS_VERSION_V2, s, hf, af, hi, ai) for s, hf, af, hi, ai in scenarios]
    v2_1 = [_match_eval(PHYSICS_VERSION_V2_1, s, hf, af, hi, ai) for s, hf, af, hi, ai in scenarios]

    def _avg(runs: list[dict[str, object]]) -> dict[str, float]:
        n = len(runs)
        return {
            "mean_gk_dist_from_goal_m": round(sum(float(r["mean_gk_dist_from_goal_m"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "mean_team_width_m": round(sum(float(r["mean_team_width_m"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "mean_team_depth_m": round(sum(float(r["mean_team_depth_m"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "total_saves": sum(int(r["saves"]) for r in runs),  # type: ignore[arg-type]
            "total_shots": sum(int(r["shots"]) for r in runs),  # type: ignore[arg-type]
            "total_passes": sum(int(r["passes"]) for r in runs),  # type: ignore[arg-type]
        }

    report = {
        "controlled_gk_scenarios": _controlled_gk_scenarios(),
        "controlled_defensive_scenarios": _controlled_defensive_scenarios(),
        "tracking_reference_limits": {
            "source": "kloppy Metrica Open Tracking (sample verified in Step 64)",
            "sample_verified": "match_id=1, 24 frames @ 25 Hz (0.96 s), 22 players + ball",
            "limits": (
                "The verified kloppy sample covers <1 second of play and is not linked to "
                "StatsBomb/ESPN players; full-match GK sweeping curves and defensive block heights "
                "cannot be statistically calibrated from this sample alone."
            ),
        },
        "v2_match_summary": _avg(v2),
        "v2_1_match_summary": _avg(v2_1),
        "v2_runs": v2,
        "v2_1_runs": v2_1,
    }
    out = Path("experiments/results/step69_gk_defense_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "gk_scenarios": report["controlled_gk_scenarios"],
        "def_scenarios": report["controlled_defensive_scenarios"],
        "v2": report["v2_match_summary"],
        "v2_1": report["v2_1_match_summary"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
