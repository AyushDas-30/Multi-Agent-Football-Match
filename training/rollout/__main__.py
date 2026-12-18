"""CLI smoke rollout and hardware benchmark runner (`python -m training.rollout`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json

from training.rollout.benchmark import benchmark_rollout
from training.rollout.schemas import ControlledTeamsMode, MultiAgentEnvConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark multi-agent simulation API rollout throughput & memory (§18 Milestone 6)."
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument(
        "--controlled-teams",
        choices=[m.value for m in ControlledTeamsMode],
        default=ControlledTeamsMode.BOTH.value,
    )
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a deterministic multi-agent rollout benchmark and print JSON telemetry."""
    args = _build_parser().parse_args(argv)
    cfg = MultiAgentEnvConfig(
        seed=args.seed,
        controlled_teams=ControlledTeamsMode(args.controlled_teams),
        action_repeat_ticks=args.action_repeat,
    )
    report = benchmark_rollout(
        cfg,
        num_steps=args.steps,
        seed=args.seed,
        device=args.device,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
