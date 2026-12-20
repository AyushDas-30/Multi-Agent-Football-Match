"""Step 54 integrated baseline runner: versions, replay integrity, throughput, frame time & AI audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from backend.api.schemas.api_models import MatchCreateRequest
from scripts.benchmark_phase4_performance import run_benchmark
from scripts.evaluate_phase4_ai import evaluate_saved_xg_model, summarize_e1_to_e8_evidence
from simulation.config import PHYSICS_VERSION_V2
from visualization.desktop.client import BackendBridge
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen


def measure_desktop_frame_time_ms(sample_frames: int = 20) -> dict[str, float]:
    app = QApplication.instance() or QApplication([])
    bridge = BackendBridge(data_dir="data")
    viewer = MatchViewerScreen(bridge)
    try:
        st = bridge.create_match(MatchCreateRequest(seed=54, max_ticks=120, nominal_half_seconds=30.0))
        viewer.bind_match(st, start_paused=True)
        viewer.toggle_play_pause()
        timings_ms: list[float] = []
        for _ in range(sample_frames):
            t0 = time.perf_counter()
            viewer._on_timer_tick(elapsed_override_s=0.016)
            viewer.pitch_canvas.grab()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        timings_ms.sort()
        return {
            "mean_ms": round(sum(timings_ms) / len(timings_ms), 2),
            "p95_ms": round(timings_ms[int(0.95 * (len(timings_ms) - 1))], 2),
        }
    finally:
        viewer.close()
        bridge.close()
        app.processEvents()


def main() -> int:
    bench = run_benchmark(max_ticks=200, batch_seeds=(1, 2, 3, 4), physics_version=PHYSICS_VERSION_V2)
    frame_times = measure_desktop_frame_time_ms()
    xg_eval = evaluate_saved_xg_model()
    e_eval = summarize_e1_to_e8_evidence()

    report = {
        "benchmark": bench,
        "desktop_frame_time": frame_times,
        "ai_evidence": {
            "xg_model_version": xg_eval.get("model_version"),
            "xg_artifact_sha256": xg_eval.get("artifact_sha256"),
            "e1_to_e8_present": e_eval.get("present"),
            "e1_to_e8_experiment_count": e_eval.get("experiment_count"),
        },
        "unresolved_research_gaps": [
            "No continuous tracking data (Metrica/SkillCorner/Sportec) installed for sprint/line-height validation",
            "Post-shot xG unavailable in basic StatsBomb Open Data",
            "MAPPO training & held-out multi-competition validation deferred to Phase 6 (Steps 60-61)",
        ],
    }
    out = Path("experiments/results/step54_integrated_baseline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
