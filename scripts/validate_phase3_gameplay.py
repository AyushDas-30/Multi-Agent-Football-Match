"""Step 42 multi-seed gameplay validation and Backlog item 1 memory check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tracemalloc

from analytics.reports.match_analytics import build_match_analytics_from_replay
from simulation.config import SimulationConfig
from simulation.events.schemas import EventOutcome, MatchEventType
from simulation.replay.player import replay_recorded_match
from simulation.run_match import run_headless_match


def run_validation(seeds: tuple[int, ...] = (11, 22, 33), max_ticks: int = 240) -> dict[str, object]:
    outcomes: list[dict[str, object]] = []
    tracemalloc.start()
    for seed in seeds:
        cfg = SimulationConfig(seed=seed)
        result = run_headless_match(
            config=cfg,
            seed=seed,
            max_ticks=max_ticks,
            nominal_half_seconds=30.0,
        )
        ver = replay_recorded_match(result.replay)
        analytics = build_match_analytics_from_replay(result.replay)
        passes_att = sum(1 for e in result.replay.events if e.event_type == MatchEventType.PASS)
        passes_cmp = sum(
            1 for e in result.replay.events
            if e.event_type == MatchEventType.PASS and e.outcome == EventOutcome.SUCCESS
        )
        shots = sum(1 for e in result.replay.events if e.event_type == MatchEventType.SHOT)
        goals = result.replay.final_world.home_score + result.replay.final_world.away_score
        outcomes.append(
            {
                "seed": seed,
                "ticks": result.replay.final_world.tick,
                "replay_matched": ver.matched,
                "passes_attempted": passes_att,
                "passes_completed": passes_cmp,
                "pass_completion_rate": round(passes_cmp / passes_att, 3) if passes_att else 0.0,
                "shots": shots,
                "goals": goals,
                "shot_map_count": len(analytics.shot_map),
                "heatmap_samples_home": analytics.home_heatmap.sample_count,
            }
        )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "physics_config_version": SimulationConfig().physics_config_version,
        "seeds": list(seeds),
        "max_ticks": max_ticks,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "all_replays_matched": all(item["replay_matched"] for item in outcomes),
        "runs": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 42 multi-seed gameplay validation.")
    parser.add_argument("--max-ticks", type=int, default=240)
    parser.add_argument("--json-out", default="experiments/results/step42_gameplay_validation.json")
    args = parser.parse_args(argv)
    report = run_validation(max_ticks=args.max_ticks)
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
