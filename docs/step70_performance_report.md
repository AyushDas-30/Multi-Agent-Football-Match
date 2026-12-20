# Performance Profiling & Optimization Report (Step 70)

Measured on `Windows-11-10.0.26300-SP0`, Python `3.13.5`, `18` CPUs, `engine_version=0.1.0`, `rule_config_version=1.0.0`, identical seeds (`42` single, `(1, 2, 3, 4)` batch). Raw outputs: `experiments/results/step70_benchmark_v2_0.json` and `experiments/results/step70_benchmark_v2_1.json`.

## 1. Bottlenecks Identified (`cProfile`, `v2.1.0`, `400` ticks)
Baseline `v2.1.0` took **`6,271.9 ms` (`63.8 t/s`)** with `11,570,398` calls (`686,774` Pydantic `validate_python`, `1,470,452` `require_finite`):
- `agents/observations.py:build_agent_observation` consumed **`4.211 s` (67.2%)**, called for all 22 players every tick even though `player_decision_interval_ticks = 4`.
- `estimate_interception_risk` ran `76,224` times (`0.842 s`) including for players without the ball.
- `sorted(world.players)` ran `8,800` times per `400` ticks (`22×` per tick) and constructed duplicate `Position2D`/`Velocity2D`/`EntitySighting` objects for every observer.
- `_in_cone_xy` called `math.hypot` + `math.atan2` `193,399` times instead of squared-distance + dot-product checks.

## 2. Implemented Safe Internal Optimizations (Zero Public Schema Changes)
1. **Shared per-tick `TickSightingCache` (`agents/observations.py`):** sorts `world.players` once per tick, caches raw `(x, y, vx, vy, available)` in `__slots__` objects, and lazily allocates at most one immutable frozen `EntitySighting` per visible entity per tick (reused across all observers on that tick).
2. **Decision-cadence fast path (`agents/player_agent.py`, `simulation/engine.py`):** for native `PlayerAgent` instances on non-decision ticks, `refresh_sightings()` / `update_sightings_only()` updates bounded sighting memory without allocating `AgentObservation` / `ObservedPlayer` / `ObservedBall`. Custom/mock subclasses keep calling `agent.observe(snapshot)` identically.
3. **On-demand `passing_lanes` (`compute_passing_lanes` kwarg):** on decision ticks, `SimulationEngine` computes `passing_lanes` only for the ball owner and restart taker (all external callers default to `True`).
4. **Dot-product sight-cone test (`_in_cone_xy`):** precomputes `(cos(facing), sin(facing))`, `sight_range_m**2`, and `cos(sight_half_angle_rad)` per observer to reject out-of-range targets without `atan2`.
- All Pydantic validation remains intact at schemas and interfaces. Exact hash parity verified: `v2.1.0` `400`-tick hash **`a9524a4b362f49dc`** identical before and after.

## 3. Before vs After Results
| Metric | Step 54 (`v2.0.0`) | Step 55 (`v2.0.0`) | Step 70 (`v2.0.0`) | Step 70 (`v2.1.0`) | Step 70 vs 54 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cProfile` `200` ticks (sim only) | `5,454.1 ms` (`36.7 t/s`) | `2,841.6 ms` (`70.4 t/s`) | **`1,131.9 ms` (`176.7 t/s`)** | — | **`4.82×`** |
| `cProfile` `400` ticks (`v2.1.0`) | — | — | — | `6,271.9 ms` → **`2,344.8 ms` (`170.6 t/s`)** | **`2.67×`** |
| Un-profiled `1,000` ticks (sim only) | — | — | **`465.9 t/s` (`23.30×` RT)** | **`420.9 t/s` (`21.05×` RT)** | **Target `200 t/s` exceeded (`2.10–2.33×`)** |
| Un-profiled `200` ticks (sim + record) | — | — | — | **`421.7 t/s` (`21.09×` RT)** | — |
| Single `200` ticks (`tracemalloc` + verify) | `14.0 t/s` | `23.7 t/s` | **`32.2 t/s` (`1.61×` RT)** | **`26.3 t/s` (`1.31×` RT)** | **`2.30×`** (`v2.0.0`) |
| Batch seq (`4×200=800` ticks, +verify) | `43.8 t/s` | `81.7 t/s` | **`110.5 t/s`** | **`92.4 t/s`** | **`2.52×`** (`v2.0.0`) |
| Batch 2-worker par (`800` ticks, +verify) | `66.0 t/s` | `133.5 t/s` | **`166.7 t/s`** | **`146.3 t/s`** | **`2.53×`** (`v2.0.0`) |
| Peak traced memory (`200` ticks) | `2.97 MB` | `2.86 MB` | **`2.85 MB`** | **`2.98 MB`** | `-4.0%` |
| Display interpolation frame time | — | — | — | **`0.1559 ms/frame`** | `<1%` of `16.67 ms` 60 FPS |
| Fresh headless first tick | — | — | `751.1 ms` (`torch=False`) | **`683.0 ms` (`torch=False`)** | — |
| Fresh desktop smoke startup | — | — | `2,370.7 ms` (`torch=False`) | **`2,309.8 ms` (`torch=False`)** | — |
| Replay & cross-worker determinism | `true / true` | `true / true` | **`true / true`** | **`true / true`** | Preserved |

- **`cProfile` call reduction (`v2.1.0`, `400` ticks):** calls `11,570,398` → **`4,571,698`** (`-60.5%`), `validate_python` `686,774` → **`210,738`** (`-69.3%`), `require_finite` `1,470,452` → **`362,915`** (`-75.3%`), `build_agent_observation` cumtime `4.211 s` → **`0.431 s`** (`9.77×`).

## 4. Target Status & Remaining Architecture Proposal
- **Single-process `200 ticks/s` sim-only target:** **MET** (`465.9 t/s` `v2.0.0`, `420.9 t/s` `v2.1.0`, `421.7 t/s` incl. replay recording).
- **Still below `200 t/s` under `tracemalloc` + replay verification:** `26.3–32.2 t/s` on `200`-tick runs because `tracemalloc` instrumentation and per-tick `verify` dominate short runs.
- **Unapplied architecture proposal (for user approval):** converting internal `PlayerState` updates inside `_step_players_physics` / `resolve_player_collisions` to mutable/slotted scratch buffers (converted back to frozen Pydantic at snapshot boundaries) could cut the remaining `45,093` `model_copy` calls (`~31%` of remaining `cProfile` time).
