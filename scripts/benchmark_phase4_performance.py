"""Step 44 match throughput, parallel determinism, and Backlog item 10 fresh-process startup timings."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc

from simulation.config import (
    PHYSICS_VERSION_V2,
    SimulationConfig,
    make_simulation_config_for_version,
)
from simulation.replay.player import replay_recorded_match
from simulation.replay.recorder import hash_world_state
from simulation.run_match import run_headless_match


def _run_one_fixture(args: tuple[int, int, str]) -> dict[str, object]:
    seed, max_ticks, physics_version = args
    cfg = make_simulation_config_for_version(physics_version, seed=seed)
    res = run_headless_match(config=cfg, seed=seed, max_ticks=max_ticks, nominal_half_seconds=30.0)
    ver = replay_recorded_match(res.replay)
    return {
        "seed": seed,
        "ticks": int(res.replay.final_world.tick),
        "replay_matched": bool(ver.matched),
        "final_hash": hash_world_state(res.replay.final_world),
        "engine_version": cfg.engine_version,
        "physics_config_version": cfg.physics_config_version,
        "rule_config_version": cfg.rule_config_version,
        "dataset_provenance": res.replay.metadata.dataset_provenance,
        "policy_versions": res.replay.metadata.policy_versions,
    }


def measure_fresh_process_startup() -> dict[str, object]:
    """Backlog item 10: time fresh Windows processes to first headless tick and desktop import."""
    headless_code = (
        "import time; t0=time.perf_counter(); "
        "from simulation.config import SimulationConfig; "
        "from simulation.run_match import run_headless_match; "
        "run_headless_match(config=SimulationConfig(seed=1), seed=1, max_ticks=1, nominal_half_seconds=30.0); "
        "import sys; print(round((time.perf_counter()-t0)*1000, 1)); "
        "print('torch_loaded=' + str('torch' in sys.modules))"
    )
    desktop_code = (
        "import time, os; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "t0=time.perf_counter(); "
        "from visualization.desktop.main_window import run_desktop_app; "
        "rc=run_desktop_app(['--headless-smoke', '--data-dir', 'data']); "
        "import sys; print(round((time.perf_counter()-t0)*1000, 1)); "
        "print('torch_loaded=' + str('torch' in sys.modules)); "
        "assert rc == 0"
    )
    h_out = subprocess.run([sys.executable, "-c", headless_code], check=True, capture_output=True, text=True).stdout.splitlines()
    d_out = subprocess.run([sys.executable, "-c", desktop_code], check=True, capture_output=True, text=True).stdout.splitlines()
    return {
        "headless_first_tick_ms": float(h_out[0]),
        "headless_torch_loaded": h_out[1] == "torch_loaded=True",
        "desktop_smoke_ms": float(d_out[0]),
        "desktop_torch_loaded": d_out[1] == "torch_loaded=True",
    }


def run_benchmark(
    max_ticks: int = 200,
    batch_seeds: tuple[int, ...] = (1, 2, 3, 4),
    physics_version: str = PHYSICS_VERSION_V2,
) -> dict[str, object]:
    tracemalloc.start()
    t0 = time.perf_counter()
    single = _run_one_fixture((42, max_ticks, physics_version))
    single_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t_seq = time.perf_counter()
    seq_results = [_run_one_fixture((s, max_ticks, physics_version)) for s in batch_seeds]
    seq_s = time.perf_counter() - t_seq

    t_par = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        par_results = list(
            pool.map(_run_one_fixture, [(s, max_ticks, physics_version) for s in batch_seeds])
        )
    par_s = time.perf_counter() - t_par

    single_ticks = int(single["ticks"])
    seq_ticks = sum(int(r["ticks"]) for r in seq_results)
    par_ticks = sum(int(r["ticks"]) for r in par_results)
    hashes_match = [r["final_hash"] for r in seq_results] == [r["final_hash"] for r in par_results]
    single_tps = round(single_ticks / single_s, 1) if single_s > 0 else 0.0
    seq_tps = round(seq_ticks / seq_s, 1) if seq_s > 0 else 0.0
    par_tps = round(par_ticks / par_s, 1) if par_s > 0 else 0.0
    startup = measure_fresh_process_startup()
    return {
        "versions": {
            "engine_version": single["engine_version"],
            "physics_config_version": single["physics_config_version"],
            "rule_config_version": single["rule_config_version"],
            "dataset_provenance": single["dataset_provenance"],
            "policy_versions": single["policy_versions"],
        },
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "single_match": {
            "requested_ticks": max_ticks,
            "ticks": single_ticks,
            "replay_matched": single["replay_matched"],
            "elapsed_ms": round(single_s * 1000.0, 1),
            "ticks_per_second": single_tps,
            "realtime_multiple_20hz": round(single_tps / 20.0, 2),
            "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        },
        "batch_parallel": {
            "fixture_count": len(batch_seeds),
            "requested_ticks_per_fixture": max_ticks,
            "seq_ticks_executed": seq_ticks,
            "par_ticks_executed": par_ticks,
            "seq_elapsed_ms": round(seq_s * 1000.0, 1),
            "seq_ticks_per_second": seq_tps,
            "par_2w_elapsed_ms": round(par_s * 1000.0, 1),
            "par_ticks_per_second": par_tps,
            "all_replays_matched": all(r["replay_matched"] for r in seq_results + par_results),
            "determinism_preserved_across_workers": hashes_match,
        },
        "startup_timings": startup,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Throughput, determinism, and startup benchmark.")
    parser.add_argument("--max-ticks", type=int, default=200)
    parser.add_argument("--physics-version", default=PHYSICS_VERSION_V2)
    parser.add_argument("--json-out", default="experiments/results/step54_performance_benchmark.json")
    args = parser.parse_args(argv)
    report = run_benchmark(max_ticks=args.max_ticks, physics_version=args.physics_version)
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
