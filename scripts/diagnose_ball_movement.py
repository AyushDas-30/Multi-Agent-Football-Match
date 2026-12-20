"""Step 36 diagnostic harness: reproduce ball movement, timing, and possession anomalies."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from simulation.ball_state import ActionOrigin, BallPossessionState, BallState
from simulation.config import PhysicsConfig, SimulationConfig
from simulation.coordinates import Position2D, distance_2d
from simulation.physics.ball import step_ball_physics
from simulation.physics.possession import resolve_possession
from simulation.pitch import Pitch
from simulation.player_state import MovementConstraints, PlayerRole, PlayerState
from simulation.replay.recorder import load_replay
from visualization.replay.playback import build_replay_trace, interpolate_world_for_display


def predict_ground_stopping_distance(speed_mps: float, friction_mps2: float, dt: float = 0.05) -> tuple[float, float]:
    """Compute discrete stopping distance (m) and travel time (s) for a ground kick."""
    ball = BallState(
        x=0.0, y=34.0, height=0.0, vx=speed_mps, vy=0.0, vz=0.0,
        possession_state=BallPossessionState.FREE,
    )
    cfg = PhysicsConfig(ball_ground_friction_mps2=friction_mps2)
    t = 0.0
    for _ in range(1000):
        if ball.ground_speed_mps <= 1e-6:
            break
        ball = step_ball_physics(ball, cfg, dt)
        t += dt
    return round(ball.x, 3), round(t, 3)


def _trace_scenario(
    name: str,
    ball: BallState,
    players: tuple[PlayerState, ...],
    physics: PhysicsConfig,
    *,
    ticks: int = 40,
    dt: float = 0.05,
    intended_receiver_id: str | None = None,
) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    prev_vx, prev_vy = ball.vx, ball.vy
    prev_owner = ball.owner_id
    owner_changes = 0
    max_step_jump_m = 0.0
    first_anomaly: str | None = None

    for tick in range(ticks):
        prev_ball = ball
        ball = step_ball_physics(ball, physics, dt)
        poss = resolve_possession(
            ball, players, physics, dt, seed=42, tick=tick,
            pre_step_ball=prev_ball, pre_step_players=players,
        )
        ball = poss.ball
        jump = distance_2d(prev_ball.position, ball.position)
        max_step_jump_m = max(max_step_jump_m, jump)
        ax = (ball.vx - prev_vx) / dt
        ay = (ball.vy - prev_vy) / dt
        if ball.owner_id != prev_owner:
            owner_changes += 1
        nearest_dist = min(distance_2d(ball.position, p.position) for p in players) if players else None
        recv_dist = None
        if intended_receiver_id is not None:
            recv = next((p for p in players if p.player_id == intended_receiver_id), None)
            recv_dist = round(distance_2d(ball.position, recv.position), 3) if recv else None
        if first_anomaly is None and jump > 2.0 and ball.possession_state == BallPossessionState.CONTROLLED:
            first_anomaly = f"tick {tick}: sudden controlled ball jump {jump:.2f} m"
        frames.append(
            {
                "tick": tick,
                "x": round(ball.x, 3),
                "y": round(ball.y, 3),
                "h": round(ball.height, 3),
                "vx": round(ball.vx, 3),
                "vy": round(ball.vy, 3),
                "ax": round(ax, 3),
                "ay": round(ay, 3),
                "state": ball.possession_state.value,
                "owner_id": ball.owner_id,
                "nearest_player_m": round(nearest_dist, 3) if nearest_dist is not None else None,
                "receiver_m": recv_dist,
            }
        )
        prev_vx, prev_vy, prev_owner = ball.vx, ball.vy, ball.owner_id

    stop_m, stop_s = predict_ground_stopping_distance(frames[0]["vx"], physics.ball_ground_friction_mps2, dt) if frames else (0.0, 0.0)
    return {
        "scenario": name,
        "ticks": ticks,
        "dt_s": dt,
        "owner_changes": owner_changes,
        "max_step_jump_m": round(max_step_jump_m, 3),
        "predicted_ground_stop_m": stop_m,
        "predicted_ground_stop_s": stop_s,
        "first_anomaly": first_anomaly,
        "samples": frames[:5] + frames[-2:],
    }


def _origin(pid: str, team_id: str, action_type: str, x: float, y: float) -> ActionOrigin:
    return ActionOrigin(
        action_id=f"diag_{pid}_{action_type}",
        player_id=pid,
        team_id=team_id,
        action_type=action_type,
        origin_tick=0,
        origin_x=x,
        origin_y=y,
    )


def run_diagnostics(replay_path: Path | None = None) -> dict[str, Any]:
    cfg = SimulationConfig()
    phys = cfg.physics
    p_a = PlayerState(player_id="a1", team_id="home", role=PlayerRole.CM, x=30.0, y=34.0, facing_angle=0.0, movement_constraints=MovementConstraints())
    p_b = PlayerState(player_id="a2", team_id="home", role=PlayerRole.ST, x=45.0, y=34.0, facing_angle=0.0, movement_constraints=MovementConstraints())
    p_long = PlayerState(player_id="a3", team_id="home", role=PlayerRole.RW, x=65.0, y=42.0, facing_angle=0.0, movement_constraints=MovementConstraints())
    def_1 = PlayerState(player_id="d1", team_id="away", role=PlayerRole.CB, x=38.0, y=34.2, facing_angle=math.pi, movement_constraints=MovementConstraints())

    scenarios = [
        _trace_scenario(
            "short_pass",
            BallState(x=30.5, y=34.0, vx=12.0, vy=0.0, possession_state=BallPossessionState.IN_FLIGHT, action_origin=_origin("a1", "home", "pass", 30.0, 34.0)),
            (p_a, p_b), phys, intended_receiver_id="a2",
        ),
        _trace_scenario(
            "long_pass",
            BallState(x=30.5, y=34.0, vx=22.0, vy=5.0, vz=8.0, possession_state=BallPossessionState.IN_FLIGHT, action_origin=_origin("a1", "home", "pass", 30.0, 34.0)),
            (p_a, p_long), phys, ticks=60, intended_receiver_id="a3",
        ),
        _trace_scenario(
            "dribble_turn",
            BallState(x=30.45, y=34.0, vx=4.0, vy=0.0, possession_state=BallPossessionState.CONTROLLED, owner_id="a1"),
            (p_a.model_copy(update={"facing_angle": math.pi}),), phys, ticks=10,
        ),
        _trace_scenario(
            "shot",
            BallState(x=85.0, y=34.0, vx=28.0, vy=1.2, vz=2.2, possession_state=BallPossessionState.IN_FLIGHT, action_origin=_origin("a2", "home", "shoot", 85.0, 34.0)),
            (p_b,), phys, ticks=25,
        ),
        _trace_scenario(
            "interception",
            BallState(x=30.5, y=34.0, vx=14.0, vy=0.2, possession_state=BallPossessionState.IN_FLIGHT, action_origin=_origin("a1", "home", "pass", 30.0, 34.0)),
            (p_a, def_1, p_b), phys, ticks=30, intended_receiver_id="a2",
        ),
        _trace_scenario(
            "rebound",
            BallState(x=30.5, y=34.0, vx=26.0, vy=0.0, possession_state=BallPossessionState.IN_FLIGHT, action_origin=_origin("a1", "home", "shoot", 30.0, 34.0)),
            (p_a, def_1), phys, ticks=30,
        ),
    ]

    report: dict[str, Any] = {
        "physics_config_version": cfg.physics_config_version,
        "tick_rate_hz": cfg.timing.tick_rate_hz,
        "carry_offset_m": phys.ball_carry_offset_m,
        "scenarios": scenarios,
        "known_baseline_findings": [
            "MatchViewerScreen used fixed 45ms timer forcing max(1, ...) ticks and interp_alpha=1.0 (0.25x/0.5x ran too fast with zero sub-tick blending).",
            "matches_ws.py was pull-only; no server-driven pub/sub push to multiple viewers.",
            "sync_controlled_ball rigidly snaps ball to 0.45m ahead of owner facing angle on turns.",
            "Free kicks lack enforced 9.15m defender setback zone.",
            "MatchAnalyticsReport read only the rolling 512-tick stream buffer instead of full replay.",
        ],
    }

    if replay_path is not None and replay_path.is_file():
        replay = load_replay(replay_path)
        trace = build_replay_trace(replay)
        ball_jumps = [
            round(distance_2d(trace[i - 1].world.ball.position, trace[i].world.ball.position), 3)
            for i in range(1, len(trace))
        ]
        # Verify display interpolation matches raw trace endpoints cleanly (0.0 -> prev, 1.0 -> next).
        endpoint_ok = True
        if len(trace) >= 2:
            mid = interpolate_world_for_display(trace[0].world, trace[1].world, 0.5)
            endpoint_ok = (mid.ball.x >= min(trace[0].world.ball.x, trace[1].world.ball.x) - 1e-6)
        report["baseline_replay"] = {
            "path": str(replay_path),
            "seed": replay.metadata.seed,
            "frames": len(trace),
            "home_team_name": replay.metadata.home_team_name,
            "away_team_name": replay.metadata.away_team_name,
            "max_ball_tick_jump_m": max(ball_jumps) if ball_jumps else 0.0,
            "interp_midpoint_valid": endpoint_ok,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 36 ball-movement diagnostic baseline.")
    parser.add_argument("--replay", default="experiments/results/step35_baseline_replay.json.gz")
    parser.add_argument("--json-out", default="experiments/results/step36_baseline_diagnostics.json")
    args = parser.parse_args(argv)

    rep = run_diagnostics(Path(args.replay))
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out), "scenarios": len(rep["scenarios"]), "baseline_replay": rep.get("baseline_replay")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
