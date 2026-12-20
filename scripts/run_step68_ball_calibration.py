"""Step 68: Before-and-after ball trajectory, energy retention, touch, and replay calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

from simulation.ball_state import BallPossessionState, BallState
from simulation.config import (
    PHYSICS_VERSION_V1,
    PHYSICS_VERSION_V2,
    PHYSICS_VERSION_V2_1,
    PhysicsConfig,
    make_simulation_config_for_version,
)
from simulation.coordinates import distance_2d
from simulation.physics.ball import step_ball_physics_substepped
from simulation.physics.possession import (
    _apply_deflection,
    compute_controlled_touch,
    compute_first_touch_error_m,
)
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import load_replay
from simulation.run_match import run_headless_match
from tactics.formations import FormationName


def _measure_detailed(
    speed_mps: float,
    vz_mps: float,
    physics: PhysicsConfig,
    *,
    dt: float = 0.05,
    substeps: int = 2,
    max_time_s: float = 12.0,
) -> dict[str, object]:
    ball = BallState(
        x=0.0,
        y=34.0,
        height=0.0,
        vx=speed_mps,
        vy=0.0,
        vz=vz_mps,
        possession_state=BallPossessionState.IN_FLIGHT if vz_mps > 0.0 else BallPossessionState.FREE,
    )
    max_h = 0.0
    bounces = 0
    first_bounce_m: float | None = None
    bounce_energy_ratios: list[float] = []
    was_airborne = vz_mps > 0.0
    elapsed = 0.0
    steps = max(1, int(round(max_time_s / dt)))
    for _ in range(steps):
        prev_speed_sq = ball.vx**2 + ball.vy**2 + ball.vz**2
        prev_vz = ball.vz
        ball = step_ball_physics_substepped(ball, physics, dt, substeps=substeps)
        elapsed += dt
        max_h = max(max_h, ball.height)
        if was_airborne and prev_vz < 0.0 and ball.vz > 0.0:
            bounces += 1
            if first_bounce_m is None:
                first_bounce_m = round(ball.x, 2)
            post_speed_sq = ball.vx**2 + ball.vy**2 + ball.vz**2
            bounce_energy_ratios.append(round(post_speed_sq / max(1e-9, prev_speed_sq), 3))
        was_airborne = ball.height > 0.0 or ball.vz > 0.0
        if not was_airborne and ball.ground_speed_mps <= 1e-4:
            break
    return {
        "stopping_distance_m": round(ball.x, 2),
        "travel_time_s": round(elapsed, 2),
        "max_height_m": round(max_h, 2),
        "bounce_count": bounces,
        "first_bounce_m": first_bounce_m,
        "bounce_energy_retained": bounce_energy_ratios,
        "final_possession_state": ball.possession_state.value,
    }


def _scenarios_for_version(version: str) -> dict[str, object]:
    cfg = make_simulation_config_for_version(version, seed=68)
    phys = cfg.physics
    kicks = {
        "short_pass_12mps": _measure_detailed(12.0, 0.0, phys, substeps=phys.ball_substeps),
        "medium_pass_18mps": _measure_detailed(18.0, 0.0, phys, substeps=phys.ball_substeps),
        "through_ball_20mps": _measure_detailed(20.0, 0.0, phys, substeps=phys.ball_substeps),
        "cross_20mps_vz8": _measure_detailed(20.0, 8.0, phys, substeps=phys.ball_substeps),
        "long_pass_22mps_vz6": _measure_detailed(22.0, 6.0, phys, substeps=phys.ball_substeps),
        "shot_30mps_vz4_5": _measure_detailed(30.0, 4.5, phys, substeps=phys.ball_substeps),
    }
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
    incoming = BallState(
        x=40.6, y=34.0, height=0.3, vx=-20.0, vy=1.0, vz=0.5, possession_state=BallPossessionState.IN_FLIGHT
    )
    blocker = PlayerState(player_id="d1", team_id="away", role=PlayerRole.CB, x=40.0, y=34.0)
    defl = _apply_deflection(incoming, blocker, phys)
    defl_speed = round(math.sqrt(defl.vx**2 + defl.vy**2 + defl.vz**2), 2)
    return {
        "physics_params": {
            "ball_ground_friction_mps2": phys.ball_ground_friction_mps2,
            "ball_air_drag_per_s": phys.ball_air_drag_per_s,
            "ball_air_drag_quadratic_per_m": phys.ball_air_drag_quadratic_per_m,
            "ball_air_drag_vertical_enabled": phys.ball_air_drag_vertical_enabled,
            "bounce_coefficient": phys.bounce_coefficient,
            "ball_bounce_horizontal_damping": phys.ball_bounce_horizontal_damping,
            "use_calibrated_bounce_friction": phys.use_calibrated_bounce_friction,
            "settle_in_flight_ball_to_free": phys.settle_in_flight_ball_to_free,
        },
        "kicks": kicks,
        "dribble_touch_high_skill_m": round(distance_2d(touch_hi.position, runner.position), 3),
        "dribble_touch_low_skill_m": round(distance_2d(touch_lo.position, runner.position), 3),
        "first_touch_err_high_skill_m": round(compute_first_touch_error_m(16.0, skill=0.9, fatigue=0.1, pressure_dist_m=4.0), 3),
        "first_touch_err_low_skill_pressured_m": round(compute_first_touch_error_m(16.0, skill=0.3, fatigue=0.7, pressure_dist_m=1.0), 3),
        "deflection_20mps_rebound_speed_mps": defl_speed,
        "deflection_possession_state": defl.possession_state.value,
    }


def _replay_checks() -> dict[str, bool]:
    results: dict[str, bool] = {}
    old_v1 = Path("experiments/results/step35_baseline_replay.json.gz")
    if old_v1.is_file():
        results["saved_step35_v1_replay_matched"] = replay_recorded_match(load_replay(old_v1)).matched
    for version in (PHYSICS_VERSION_V1, PHYSICS_VERSION_V2, PHYSICS_VERSION_V2_1):
        cfg = make_simulation_config_for_version(version, seed=680)
        match = run_headless_match(
            config=cfg,
            seed=680,
            home_formation=FormationName.FOUR_THREE_THREE,
            away_formation=FormationName.FOUR_FOUR_TWO,
            max_ticks=200,
            nominal_half_seconds=30.0,
            record_replay=True,
        )
        assert match.replay is not None
        results[f"live_{version}_replay_matched"] = replay_recorded_match(match.replay).matched
    return results


def main() -> int:
    report = {
        "versions": {
            PHYSICS_VERSION_V1: _scenarios_for_version(PHYSICS_VERSION_V1),
            PHYSICS_VERSION_V2: _scenarios_for_version(PHYSICS_VERSION_V2),
            PHYSICS_VERSION_V2_1: _scenarios_for_version(PHYSICS_VERSION_V2_1),
        },
        "replay_regressions": _replay_checks(),
    }
    out = Path("experiments/results/step68_ball_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "v2_long_pass": report["versions"][PHYSICS_VERSION_V2]["kicks"]["long_pass_22mps_vz6"],  # type: ignore[index]
        "v2_1_long_pass": report["versions"][PHYSICS_VERSION_V2_1]["kicks"]["long_pass_22mps_vz6"],  # type: ignore[index]
        "v2_shot": report["versions"][PHYSICS_VERSION_V2]["kicks"]["shot_30mps_vz4_5"],  # type: ignore[index]
        "v2_1_shot": report["versions"][PHYSICS_VERSION_V2_1]["kicks"]["shot_30mps_vz4_5"],  # type: ignore[index]
        "replays": report["replay_regressions"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
