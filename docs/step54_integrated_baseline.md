# Integrated Baseline Report (Step 54)

Recorded from `python -m scripts.run_step54_baseline` and saved to `experiments/results/step54_integrated_baseline.json`.

## Versions & Hardware
- **Engine / Physics / Rules:** `0.1.0` / `2.0.0` / `1.0.0`
- **Policies:** `outfield=rule_based_v1`, `goalkeeper=simple_goalkeeper_v1`
- **Dataset provenance:** `synthetic_stage1_baseline`
- **Platform:** `Windows-11-10.0.26300-SP0`, Python `3.13.5`, `18` CPUs

## Measured Throughput (ticks actually executed, incl. replay verification)
- **Single match (`200` executed ticks, `tracemalloc` active):** `14,335.8 ms` → **`14.0 ticks/s`** (`0.70x` of 20 Hz, `2.97 MB` peak traced memory, `replay_matched=true`)
- **Batch sequential (`4 × 200 = 800` ticks):** `18,246.6 ms` → **`43.8 ticks/s`** (`all_replays_matched=true`)
- **Batch 2-worker parallel (`4 × 200 = 800` ticks):** `12,125.3 ms` → **`66.0 ticks/s`** (`determinism_preserved_across_workers=true`, `all_replays_matched=true`)
- **Target gap:** Initial target is `200 ticks/s` at 20 Hz; profiling and optimization follow in Step 55.

## Startup & Desktop Frame Times
- **Headless fresh process to first tick:** `711.1 ms` (`torch_loaded=false`)
- **Desktop offscreen smoke startup:** `2,170.4 ms` (`torch_loaded=false`)
- **Screen 5 frame time (20 frames):** `mean=7.3 ms`, `p95=20.3 ms`

## AI Evaluation & Open Research Gaps
- **Saved xG model:** `logistic_xg_v1` (`sha256: 710081587164eed0495b1b3e70dba817b239d39184eefc8799468d28ad948efe`)
- **Experiment suite:** `e1_to_e8_suite.json` present (`8` experiments)
- **Unresolved gaps:** No continuous tracking dataset installed; no post-shot xG; MAPPO training & held-out multi-competition validation remain in Phase 6.
