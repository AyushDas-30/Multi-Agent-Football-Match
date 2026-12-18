"""CLI for executing controlled Step 21 E1-E8 research experiments (`python -m training.experiments`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from training.experiments.report import save_research_report_markdown
from training.experiments.runner import run_experiment_suite
from training.experiments.schemas import (
    ExperimentId,
    ExperimentSuiteConfig,
    load_experiment_suite_config,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute controlled Step 21 research experiments E1-E8 (§20.4)."
    )
    parser.add_argument(
        "--config",
        default="experiments/configs/research_suite.yaml",
        help="Path to frozen YAML/JSON ExperimentSuiteConfig.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[e.value for e in ExperimentId],
        default=None,
        help="Subset of experiments (default runs E1..E8).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--mappo-steps", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--reports-dir", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run controlled research experiment suite, persist JSON + Markdown outputs, and print summary."""
    args = _build_parser().parse_args(argv)
    cfg = (
        load_experiment_suite_config(args.config)
        if Path(args.config).exists()
        else ExperimentSuiteConfig()
    )
    updates: dict[str, object] = {}
    if args.seeds is not None:
        updates["seeds"] = tuple(args.seeds)
    if args.max_ticks is not None:
        updates["max_ticks_per_match"] = args.max_ticks
    if args.mappo_steps is not None:
        updates["mappo_train_steps"] = args.mappo_steps
    if args.results_dir is not None:
        updates["results_dir"] = args.results_dir
    if args.reports_dir is not None:
        updates["reports_dir"] = args.reports_dir
    if updates:
        cfg = cfg.model_copy(update=updates)

    selected = tuple(ExperimentId(x) for x in args.experiments) if args.experiments else None
    report = run_experiment_suite(cfg, experiment_ids=selected)

    json_path = Path(cfg.results_dir) / "e1_to_e8_suite.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md_path = save_research_report_markdown(
        report, Path(cfg.reports_dir) / "research_experiments_report.md"
    )
    concise = {
        "json_report": str(json_path),
        "markdown_report": str(md_path),
        "seeds": list(report.seeds),
        "highest_verified_claim_level": report.highest_verified_claim_level,
        "experiments_completed": list(report.experiments.keys()),
        "conclusions": {k: v.conclusion for k, v in report.experiments.items()},
    }
    print(json.dumps(concise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
