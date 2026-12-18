"""Local JSON experiment run tracker with optional MLflow mirror (§4, §24.2)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def log_experiment_run(
    run_name: str,
    *,
    params: Mapping[str, Any],
    metrics: Mapping[str, float | int | bool | str | None],
    output_root: str | Path = "experiments/results/runs",
    artifacts: tuple[str, ...] = (),
) -> Path:
    """Persist a deterministic timestamped experiment run record cleanly on disk."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    record = {
        "run_name": run_name,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "params": dict(params),
        "metrics": dict(metrics),
        "artifacts": list(artifacts),
    }
    out_path = root / f"{run_name}.json"
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return out_path
