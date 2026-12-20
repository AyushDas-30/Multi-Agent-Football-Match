# Performance Profiling & Optimization Report (Step 55)

Measured on `Windows-11-10.0.26300-SP0`, Python `3.13.5`, `18` CPUs, `engine_version=0.1.0`, `physics_config_version=2.0.0`, `rule_config_version=1.0.0`, identical seeds (`42` single, `(1, 2, 3, 4)` batch).

## 1. Bottleneck Identification (`cProfile`, 200 ticks)
- `agents/observations.py:build_agent_observation` consumed **`4.477 s` of `5.454 s` (82.1%)**.
- Cause: repeated allocations of frozen Pydantic `Position2D` / `Velocity2D` objects inside `_observe_other_player`, `is_position_in_sight_cone`, and `_segment_point_distance` (`932,848` `validate_python` calls and `2,033,762` `require_finite` calls in 200 ticks).

## 2. Implemented Optimization
- In `agents/observations.py`:
  - Replaced repeated `observer.position` / `other.position` / `other.velocity` property calls with raw coordinate math (`math.hypot`, `math.atan2`) in `is_position_in_sight_cone`, `_segment_point_distance_xy`, `estimate_interception_risk`, and `_observe_other_player`.
  - Hoisted `ball_pos` / `ball_vel` in `_observe_ball`, `other_pos` / `other_vel` in `_observe_other_player`, and `observer_pos` in `build_agent_observation`.
  - Note: also tested `model_construct` (Pass 2), which measured **slower** (`3,641.7 ms`, `54.9 t/s`) than Pydantic v2 Rust-backed validation (`2,841.6 ms`, `70.4 t/s`), so Pass 2 was reverted.

## 3. Before vs After Results

| Metric | Step 54 Before | Step 55 After | Improvement |
| --- | ---: | ---: | ---: |
| `cProfile` 200 ticks (sim only) | `5,454.1 ms` (`36.7 t/s`) | `2,841.6 ms` (`70.4 t/s`) | **1.92x** |
| Single match (200 ticks, `tracemalloc` + replay verify) | `14,335.8 ms` (`14.0 t/s`, `0.70x` RT) | `8,423.4 ms` (`23.7 t/s`, `1.19x` RT) | **1.70x** |
| Batch sequential (`4 × 200 = 800` ticks, incl. verify) | `18,246.6 ms` (`43.8 t/s`) | `9,787.0 ms` (`81.7 t/s`) | **1.86x** |
| Batch 2-worker parallel (`800` ticks, incl. verify) | `12,125.3 ms` (`66.0 t/s`) | `5,992.6 ms` (`133.5 t/s`) | **2.02x** |
| Single-match peak traced memory | `2.97 MB` | `2.86 MB` | -3.7% |
| Total function calls (`cProfile`) | `10,475,388` | `5,264,802` | -49.7% |
| Pydantic `validate_python` calls | `932,848` | `341,441` | -63.4% |
| Replay & cross-worker determinism | `true` / `true` | `true` / `true` | Identical |

Artifacts: `experiments/results/step54_integrated_baseline.json` and `experiments/results/step55_after_optimization.json`.

## 4. Remaining Gap to 200 ticks/s Target
- Single-match sim-only reached **`70.4 ticks/s`** (2-worker batch incl. replay verify reached **`133.5 ticks/s`**). The initial `200 ticks/s` single-process target remains unmet because internal per-tick `ObservedPlayer` / `EntitySighting` objects are still frozen Pydantic models (`341,441` validations per 200 ticks). Switching internal hot-path observation structs to `@dataclass(frozen=True, slots=True)` is proposed as an architecture improvement for user approval.
