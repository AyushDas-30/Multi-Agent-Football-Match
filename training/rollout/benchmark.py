"""Pre-training multi-agent rollout throughput, RAM/GPU, and buffer budget benchmark (§18)."""

from __future__ import annotations

import os
import time
import tracemalloc

import numpy as np

from training.rollout.encoding import AGENT_OBS_DIM, GLOBAL_STATE_DIM
from training.rollout.env import FootballMultiAgentEnv
from training.rollout.schemas import MultiAgentEnvConfig, RolloutBenchmarkReport


def _process_rss_mb() -> float | None:
    try:
        import resource  # POSIX

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(usage) / 1024.0
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):  # type: ignore[attr-defined]
            return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def _peak_gpu_mb(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def benchmark_rollout(
    env_config: MultiAgentEnvConfig | None = None,
    *,
    num_steps: int = 40,
    seed: int = 42,
    device: str = "cpu",
    max_ram_budget_mb: float = 2048.0,
) -> RolloutBenchmarkReport:
    """Measure rollout speed, peak RAM/GPU memory, and 100k-step budget before MAPPO training."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    cfg = env_config or MultiAgentEnvConfig(seed=seed)
    env = FootballMultiAgentEnv(cfg)
    rng = np.random.default_rng(seed)

    tracemalloc.start()
    start_s = time.perf_counter()
    ticks_executed = 0
    steps_ran = 0
    _, infos = env.reset(seed=seed)
    for _ in range(num_steps):
        if not env.agents:
            _, infos = env.reset(seed=seed + steps_ran)
        masks = env.action_masks()
        actions = {
            aid: env.action_space(aid).sample(rng, mask=masks.get(aid))
            for aid in env.agents
        }
        _, _, _, _, infos = env.step(actions)
        any_info = next(iter(infos.values()), None)
        ticks_executed += int(any_info["ticks_ran"]) if any_info is not None else cfg.action_repeat_ticks
        steps_ran += 1

    elapsed_s = max(1e-6, time.perf_counter() - start_s)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    steps_per_sec = steps_ran / elapsed_s
    ticks_per_sec = ticks_executed / elapsed_s
    peak_traced_mb = peak_bytes / (1024.0 * 1024.0)
    rss_mb = _process_rss_mb()
    gpu_mb = _peak_gpu_mb(device)

    n_agents = max(1, len(env.possible_agents))
    bytes_per_step = n_agents * ((AGENT_OBS_DIM + 16) * 4) + (GLOBAL_STATE_DIM * 4)
    buffer_mb_per_10k = (bytes_per_step * 10_000) / (1024.0 * 1024.0)
    est_min_100k = (100_000.0 / steps_per_sec) / 60.0

    recs: list[str] = []
    if rss_mb is not None and rss_mb > max_ram_budget_mb:
        recs.append("Reduce parallel match workers or rollout buffer length to stay under RAM cap.")
    if est_min_100k > 90.0:
        recs.append("Increase action_repeat_ticks or lower max_ticks per episode for faster wall-clock iteration.")
    if not recs:
        recs.append("Hardware throughput and memory fit cleanly within budget for Step 20 MAPPO.")

    return RolloutBenchmarkReport(
        device=device,
        steps_benchmarked=steps_ran,
        ticks_executed=ticks_executed,
        controlled_agents=n_agents,
        elapsed_seconds=elapsed_s,
        env_steps_per_sec=steps_per_sec,
        sim_ticks_per_sec=ticks_per_sec,
        peak_traced_ram_mb=peak_traced_mb,
        process_rss_mb=rss_mb,
        peak_gpu_mb=gpu_mb,
        estimated_minutes_per_100k_steps=est_min_100k,
        estimated_buffer_storage_mb_per_10k_steps=buffer_mb_per_10k,
        budget_ok=(len(recs) == 1 and recs[0].startswith("Hardware")),
        recommendations=tuple(recs),
    )
