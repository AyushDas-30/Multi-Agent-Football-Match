"""Step 58: Validate ball/movement physics, StatsBomb reference distributions, and team spacing."""

from __future__ import annotations

import json
import math
from pathlib import Path

from player_model.ingestion.storage import load_ingested_dataset
from simulation.ball_state import BallPossessionState, BallState
from simulation.config import PHYSICS_VERSION_V2, make_simulation_config_for_version
from simulation.coordinates import Position2D, distance_2d
from simulation.physics.ball import measure_kick_trajectory
from simulation.physics.possession import compute_controlled_touch, compute_first_touch_error_m
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.run_match import run_headless_match
from tactics.formations import FormationName


def _statsbomb_reference(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    bundle = load_ingested_dataset(path)
    pass_dists: list[float] = []
    pass_cmp = 0
    pass_tot = 0
    shot_dists: list[float] = []
    shot_xgs: list[float] = []
    carries = 0
    dribbles = 0
    for e in bundle.events:
        et = e.event_type.lower()
        if et == "pass":
            pass_tot += 1
            if e.outcome is None or e.outcome.lower() in {"complete", "completed", "success"}:
                pass_cmp += 1
            if None not in (e.start_x_m, e.start_y_m, e.end_x_m, e.end_y_m):
                pass_dists.append(math.hypot(float(e.end_x_m - e.start_x_m), float(e.end_y_m - e.start_y_m)))  # type: ignore[operator]
        elif et == "shot":
            if None not in (e.start_x_m, e.start_y_m):
                shot_dists.append(math.hypot(105.0 - float(e.start_x_m), 34.0 - float(e.start_y_m)))  # type: ignore[arg-type]
            if e.xg is not None:
                shot_xgs.append(float(e.xg))
        elif et == "carry":
            carries += 1
        elif et in {"dribble", "take_on"}:
            dribbles += 1
    pass_dists.sort()
    shot_dists.sort()
    return {
        "matches": len(bundle.matches),
        "events": len(bundle.events),
        "passes_total": pass_tot,
        "pass_completion_pct": round(100.0 * pass_cmp / max(1, pass_tot), 1),
        "pass_distance_mean_m": round(sum(pass_dists) / max(1, len(pass_dists)), 2),
        "pass_distance_median_m": round(pass_dists[len(pass_dists) // 2], 2) if pass_dists else 0.0,
        "shots_total": len(shot_dists),
        "shot_distance_mean_m": round(sum(shot_dists) / max(1, len(shot_dists)), 2) if shot_dists else 0.0,
        "shot_xg_mean": round(sum(shot_xgs) / max(1, len(shot_xgs)), 3) if shot_xgs else 0.0,
        "carries_total": carries,
        "dribbles_total": dribbles,
    }


def _controlled_scenarios() -> dict[str, object]:
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=58)
    phys = cfg.physics
    short_p = measure_kick_trajectory(12.0, 0.0, phys)
    long_p = measure_kick_trajectory(22.0, 6.0, phys)
    shot = measure_kick_trajectory(30.0, 4.5, phys)
    runner = PlayerState(
        player_id="p1",
        team_id="home",
        role=PlayerRole.CM,
        x=40.0,
        y=34.0,
        vx=6.0,
        facing_angle=0.0,
        stamina=85.0,
        movement_constraints=MovementConstraints(),
    )
    ball = BallState(x=40.45, y=34.0, possession_state=BallPossessionState.CONTROLLED, owner_id="p1")
    touch_hi = compute_controlled_touch(ball, runner, phys, skill=0.9)
    touch_lo = compute_controlled_touch(ball, runner, phys, skill=0.3)
    return {
        "short_pass_12mps": short_p,
        "long_pass_22mps_lofted": long_p,
        "shot_30mps_lofted": shot,
        "dribble_touch_distance_high_skill_m": round(distance_2d(touch_hi.position, runner.position), 3),
        "dribble_touch_distance_low_skill_m": round(distance_2d(touch_lo.position, runner.position), 3),
        "first_touch_err_high_skill_m": round(compute_first_touch_error_m(16.0, skill=0.9, fatigue=0.1, pressure_dist_m=4.0), 3),
        "first_touch_err_low_skill_pressured_m": round(compute_first_touch_error_m(16.0, skill=0.3, fatigue=0.7, pressure_dist_m=1.0), 3),
    }


def _team_shape_metrics(home_f: FormationName, away_f: FormationName, seed: int) -> dict[str, object]:
    cfg = make_simulation_config_for_version(PHYSICS_VERSION_V2, seed=seed)
    res = run_headless_match(
        config=cfg,
        seed=seed,
        home_formation=home_f,
        away_formation=away_f,
        max_ticks=400,
        nominal_half_seconds=30.0,
    )
    w = res.final_world
    out: dict[str, object] = {
        "seed": seed,
        "home_formation": home_f.value,
        "away_formation": away_f.value,
        "ticks": int(w.tick),
        "passes": res.summary.passes_attempted,
        "shots": res.summary.shots_attempted,
        "goals": res.summary.goals,
        "restarts": res.summary.boundary_restarts,
    }
    for tid in ("home", "away"):
        team_p = [p for p in w.players if p.team_id == tid and p.role != PlayerRole.GK]
        gk = next(p for p in w.players if p.team_id == tid and p.role == PlayerRole.GK)
        xs = [p.x for p in team_p]
        ys = [p.y for p in team_p]
        goal_x = 0.0 if tid == "home" else 105.0
        out[f"{tid}_width_m"] = round(max(ys) - min(ys), 2)
        out[f"{tid}_depth_m"] = round(max(xs) - min(xs), 2)
        out[f"{tid}_gk_dist_from_goal_m"] = round(distance_2d(gk.position, Position2D(x=goal_x, y=34.0)), 2)
    return out


def main() -> int:
    report = {
        "statsbomb_reference": _statsbomb_reference(Path("data/processed/statsbomb_9_281/dataset_bundle.json.gz")),
        "controlled_physics_scenarios": _controlled_scenarios(),
        "formation_shape_samples": [
            _team_shape_metrics(FormationName.FOUR_THREE_THREE, FormationName.FOUR_FOUR_TWO, 581),
            _team_shape_metrics(FormationName.FOUR_FOUR_TWO, FormationName.FOUR_THREE_THREE, 582),
        ],
    }
    out = Path("experiments/results/step58_realism_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
