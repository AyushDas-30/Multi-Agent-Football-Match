"""Verify config parity, required §24.4 docs, model cards, reports, and replay determinism."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]


def _default_root() -> Path:
    if (_ROOT / "configs" / "simulation_default.yaml").is_file():
        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))
        return _ROOT
    return Path.cwd()


_default_root()

from simulation.config import SimulationConfig, load_simulation_config
from simulation.replay.player import replay_recorded_match
from simulation.run_match import run_headless_match
from training.experiments.schemas import load_experiment_suite_config

REQUIRED_DOCS: tuple[str, ...] = (
    "README.md",
    "docs/architecture.md",
    "docs/data_sources.md",
    "docs/player_profile_schema.md",
    "docs/action_space.md",
    "docs/reward_function.md",
    "docs/simulation_rules.md",
    "docs/api_reference.md",
    "docs/experiment_protocol.md",
    "docs/reproducibility.md",
)


def run_reproducibility_check(
    root: Path = _ROOT,
    *,
    seed: int = 42,
    ticks: int = 60,
) -> dict[str, Any]:
    """Run deterministic checks and return a structured reproducibility manifest."""
    checks: dict[str, bool] = {}

    # 1. Config YAML parity.
    default_yaml = root / "configs" / "simulation_default.yaml"
    checks["simulation_config_yaml_parity"] = (
        load_simulation_config(default_yaml) == SimulationConfig()
    )

    # 2. Frozen experiment config validation.
    exp_yaml = root / "experiments" / "configs" / "research_suite.yaml"
    suite_cfg = load_experiment_suite_config(exp_yaml)
    checks["experiment_suite_config_valid"] = len(suite_cfg.seeds) >= 2

    # 3. Required §24.4 documentation present & non-empty.
    missing_docs = [
        rel for rel in REQUIRED_DOCS if not (root / rel).exists() or (root / rel).stat().st_size == 0
    ]
    checks["required_docs_present"] = len(missing_docs) == 0

    # 4. Deterministic replay hash verification.
    run_a = run_headless_match(seed=seed, max_ticks=ticks, hash_interval_ticks=15)
    run_b = run_headless_match(seed=seed, max_ticks=ticks, hash_interval_ticks=15)
    replay_ok = run_a.replay is not None and replay_recorded_match(run_a.replay).matched
    checks["seed_determinism_exact"] = (
        run_a.summary.final_state_hash == run_b.summary.final_state_hash
    )
    checks["replay_verification_passed"] = replay_ok
    checks["zero_illegal_states"] = (
        run_a.summary.boundary_violations == 0 and run_a.summary.illegal_possession_states == 0
    )

    # 5. Saved artifact/model card inspection.
    artifacts = {
        "e1_to_e8_suite_json": (root / "experiments" / "results" / "e1_to_e8_suite.json").exists(),
        "research_report_md": (root / "experiments" / "reports" / "research_experiments_report.md").exists(),
        "imitation_model_card": (root / "experiments" / "results" / "imitation_statsbomb_9_281" / "model_card.md").exists(),
        "mappo_model_card": (root / "experiments" / "results" / "mappo_baseline" / "model_card.md").exists(),
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "ticks": ticks,
        "final_state_hash": run_a.summary.final_state_hash,
        "checks": checks,
        "missing_docs": missing_docs,
        "saved_artifacts_present": artifacts,
        "all_checks_passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify project reproducibility checks (§24.2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ticks", type=int, default=60)
    parser.add_argument("--root", default=None, help="Optional project root directory.")
    parser.add_argument("--json-out", default=None, help="Optional JSON manifest output path.")
    args = parser.parse_args(argv)

    root = Path(args.root) if args.root else _default_root()
    manifest = run_reproducibility_check(root=root, seed=args.seed, ticks=args.ticks)
    text = json.dumps(manifest, indent=2)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if manifest["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
