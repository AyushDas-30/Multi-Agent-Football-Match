"""Step 67: Multi-seed, multi-formation gameplay comparison (v2.0 vs v2.1) against StatsBomb."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from player_model.ingestion.storage import load_ingested_dataset
from simulation.config import (
    PHYSICS_VERSION_V2,
    PHYSICS_VERSION_V2_1,
    make_simulation_config_for_version,
)
from simulation.events.schemas import MatchEvent, MatchEventType
from simulation.replay.player import replay_recorded_match
from simulation.run_match import run_headless_match
from tactics.formations import FormationName
from tactics.instructions import BuildUpStyle, TeamInstruction


def _statsbomb_rates(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    bundle = load_ingested_dataset(path)
    n_matches = max(1, len(bundle.matches))
    sim_minutes = n_matches * 90.0
    passes = [e for e in bundle.events if e.event_type.lower() == "pass"]
    shots = [e for e in bundle.events if e.event_type.lower() == "shot"]
    complete = sum(
        1 for e in passes if e.outcome is None or e.outcome.lower() in {"complete", "completed", "success"}
    )
    carries = sum(1 for e in bundle.events if e.event_type.lower() == "carry")
    return {
        "matches": len(bundle.matches),
        "approx_minutes": sim_minutes,
        "passes_total": len(passes),
        "passes_per_match_min_combined": round(len(passes) / sim_minutes, 2),
        "pass_completion_pct": round(100.0 * complete / max(1, len(passes)), 1),
        "shots_total": len(shots),
        "shots_per_match_min_combined": round(len(shots) / sim_minutes, 2),
        "carries_per_match_min_combined": round(carries / sim_minutes, 2),
    }


def _estimate_pass_outcomes(
    events: tuple[MatchEvent, ...], home_attacks_pos: bool = True
) -> tuple[int, int, int, float]:
    """Estimate (passes, completed, progressive, mean_dist_m) from subsequent team events."""
    pass_events = [e for e in events if e.event_type == MatchEventType.PASS]
    total = len(pass_events)
    if total == 0:
        return (0, 0, 0, 0.0)
    completed = 0
    progressive = 0
    dists: list[float] = []
    idx_by_id = {e.event_id: i for i, e in enumerate(events)}
    for p_evt in pass_events:
        if p_evt.start_position is not None and p_evt.end_position is not None:
            dx = p_evt.end_position.x - p_evt.start_position.x
            dy = p_evt.end_position.y - p_evt.start_position.y
            dists.append((dx * dx + dy * dy) ** 0.5)
            att_pos = home_attacks_pos if p_evt.team_id == "home" else not home_attacks_pos
            fwd = dx if att_pos else -dx
            if fwd >= 5.0:
                progressive += 1
        start_idx = idx_by_id[p_evt.event_id]
        next_action = next(
            (
                ev
                for ev in events[start_idx + 1 :]
                if ev.event_type
                in {
                    MatchEventType.PASS,
                    MatchEventType.SHOT,
                    MatchEventType.CLEARANCE,
                    MatchEventType.SAVE,
                    MatchEventType.GOAL,
                    MatchEventType.THROW_IN,
                    MatchEventType.GOAL_KICK,
                    MatchEventType.CORNER_KICK,
                    MatchEventType.STOPPAGE,
                    MatchEventType.INTERCEPTION,
                }
            ),
            None,
        )
        if next_action is not None and next_action.team_id == p_evt.team_id and next_action.event_type in {
            MatchEventType.PASS,
            MatchEventType.SHOT,
        }:
            completed += 1
    mean_dist = sum(dists) / len(dists) if dists else 0.0
    return (total, completed, progressive, round(mean_dist, 2))


def _run_case(
    version: str,
    seed: int,
    home_f: FormationName,
    away_f: FormationName,
    *,
    max_ticks: int = 1802,
    home_instruction: TeamInstruction | None = None,
    away_instruction: TeamInstruction | None = None,
    verify_replay: bool = False,
) -> dict[str, object]:
    cfg = make_simulation_config_for_version(version, seed=seed)
    res = run_headless_match(
        config=cfg,
        seed=seed,
        home_formation=home_f,
        away_formation=away_f,
        home_instruction=home_instruction,
        away_instruction=away_instruction,
        max_ticks=max_ticks,
        nominal_half_seconds=45.0,
        record_replay=verify_replay,
    )
    sim_minutes = max(1e-6, res.summary.ticks_executed / float(cfg.timing.tick_rate_hz) / 60.0)
    ec = Counter(e.event_type.value for e in res.events)
    p_tot, p_cmp, p_prog, p_dist = _estimate_pass_outcomes(res.events)
    poss_total = sum(res.summary.possession_ticks_by_team.values())
    poss_pct = round(100.0 * poss_total / max(1, res.summary.ticks_executed), 1)
    replay_matched: bool | None = None
    if verify_replay and res.replay is not None:
        rp = replay_recorded_match(res.replay)
        replay_matched = rp.matched
    return {
        "version": version,
        "seed": seed,
        "home_formation": home_f.value,
        "away_formation": away_f.value,
        "ticks": res.summary.ticks_executed,
        "sim_minutes": round(sim_minutes, 2),
        "passes": p_tot,
        "passes_per_min": round(p_tot / sim_minutes, 2),
        "est_pass_completion_pct": round(100.0 * p_cmp / max(1, p_tot), 1),
        "progressive_passes": p_prog,
        "mean_pass_distance_m": p_dist,
        "shots": res.summary.shots_attempted,
        "shots_per_min": round(res.summary.shots_attempted / sim_minutes, 2),
        "goals": res.summary.goals,
        "saves": ec["save"],
        "action_rejected": ec["action_rejected"],
        "boundary_restarts": res.summary.boundary_restarts,
        "controlled_possession_pct": poss_pct,
        "possession_ticks_by_team": res.summary.possession_ticks_by_team,
        "illegal_possession_states": res.summary.illegal_possession_states,
        "boundary_violations": res.summary.boundary_violations,
        "replay_matched": replay_matched,
        "final_state_hash": res.summary.final_state_hash,
    }


def main() -> int:
    matchups = [
        (101, FormationName.FOUR_THREE_THREE, FormationName.FOUR_FOUR_TWO),
        (202, FormationName.FOUR_FOUR_TWO, FormationName.FOUR_THREE_THREE),
        (303, FormationName.FOUR_THREE_THREE, FormationName.FOUR_THREE_THREE),
        (404, FormationName.FOUR_FOUR_TWO, FormationName.FOUR_FOUR_TWO),
    ]
    v2_runs = [_run_case(PHYSICS_VERSION_V2, s, hf, af, verify_replay=(s == 101)) for s, hf, af in matchups]
    v2_1_runs = [_run_case(PHYSICS_VERSION_V2_1, s, hf, af, verify_replay=True) for s, hf, af in matchups]

    short_run = _run_case(
        PHYSICS_VERSION_V2_1,
        101,
        FormationName.FOUR_THREE_THREE,
        FormationName.FOUR_FOUR_TWO,
        home_instruction=TeamInstruction(formation=FormationName.FOUR_THREE_THREE, build_up=BuildUpStyle.SHORT),
        away_instruction=TeamInstruction(formation=FormationName.FOUR_FOUR_TWO, build_up=BuildUpStyle.DIRECT),
    )
    direct_run = _run_case(
        PHYSICS_VERSION_V2_1,
        101,
        FormationName.FOUR_THREE_THREE,
        FormationName.FOUR_FOUR_TWO,
        home_instruction=TeamInstruction(formation=FormationName.FOUR_THREE_THREE, build_up=BuildUpStyle.DIRECT),
        away_instruction=TeamInstruction(formation=FormationName.FOUR_FOUR_TWO, build_up=BuildUpStyle.SHORT),
    )

    def _agg(runs: list[dict[str, object]]) -> dict[str, float]:
        n = len(runs)
        return {
            "mean_passes_per_min": round(sum(float(r["passes_per_min"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "mean_shots_per_min": round(sum(float(r["shots_per_min"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "mean_controlled_poss_pct": round(sum(float(r["controlled_possession_pct"]) for r in runs) / n, 1),  # type: ignore[arg-type]
            "mean_pass_completion_pct": round(sum(float(r["est_pass_completion_pct"]) for r in runs) / n, 1),  # type: ignore[arg-type]
            "mean_progressive_passes": round(sum(int(r["progressive_passes"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "mean_action_rejected": round(sum(int(r["action_rejected"]) for r in runs) / n, 2),  # type: ignore[arg-type]
            "total_illegal_states": sum(int(r["illegal_possession_states"]) for r in runs),  # type: ignore[arg-type]
            "total_boundary_violations": sum(int(r["boundary_violations"]) for r in runs),  # type: ignore[arg-type]
        }

    report = {
        "statsbomb_reference": _statsbomb_rates(Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")),
        "v2_summary": _agg(v2_runs),
        "v2_1_summary": _agg(v2_1_runs),
        "v2_runs": v2_runs,
        "v2_1_runs": v2_1_runs,
        "tactical_comparison": {
            "home_short_vs_away_direct": short_run,
            "home_direct_vs_away_short": direct_run,
        },
        "repeatability_check": (
            _run_case(PHYSICS_VERSION_V2_1, 101, FormationName.FOUR_THREE_THREE, FormationName.FOUR_FOUR_TWO)["final_state_hash"]
            == v2_1_runs[0]["final_state_hash"]
        ),
    }
    out = Path("experiments/results/step67_gameplay_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"statsbomb": report["statsbomb_reference"], "v2": report["v2_summary"], "v2_1": report["v2_1_summary"], "repeat": report["repeatability_check"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
