# Automated Regression Test Report (Step 56)

## Full Suite Result
- Command: `pytest -q`
- Outcome: **`178 passed, 0 failed, 0 skipped, 2 warnings in 210.02s (0:03:30)`**
- Existing v1 baseline replay compatibility (`experiments/results/step35_baseline_replay.json.gz`, `physics_config_version=1.0.0`): explicitly asserted and verified (`matched=True`) in `test_phase4_release.py` and `test_step47_live_physics_v2.py`.

## Conditional Passes Replaced with Explicit Skips
- `tests/unit/test_phase4_release.py`: `extra_sub is None` and missing `step35_baseline_replay.json.gz` now raise `pytest.skip(...)` with clear reasons instead of silently passing.
- `tests/unit/test_step47_live_physics_v2.py`: missing `step35_baseline_replay.json.gz` now calls `pytest.skip(...)` instead of silently passing.
- `tests/unit/test_behavioural_fidelity_evaluation.py`, `tests/unit/test_imitation_learning.py`, and `tests/unit/test_research_experiments.py`: missing local StatsBomb behaviour datasets/checkpoints now call `pytest.skip(...)` instead of returning silently.

## Unresolved Upstream Warnings
- **`StarletteDeprecationWarning`** (`starlette 1.6.0` + `httpx 0.28.1`; `httpx2` not installed): `Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
- **`DeprecationWarning`** (`starlette 1.6.0` + `anyio 4.15.0` at `starlette/testclient.py:53`): `The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.`
- Both originate inside upstream dependency packages; no project-code changes suppress them, and upgrading/installing `httpx2` is left for user approval.

## Coverage Map (Steps 47–55)
- Live v2 physics (`test_step47_live_physics_v2.py`): controlled dribble, led/arrival pass, shot substepping, first-touch error, free-kick setback, v1/v2 replay parity.
- Substitution replay mismatch & backward interpolation (`test_step48_49_playback_and_sub_replay.py`): all 5 playback speeds, multi-step catch-up, pause/step/period transitions, tick 3 repro, repeated finalization, multi-sub parity.
- Bench selection reset (`test_step50_bench_selections.py`), authoritative clock & bounded WS queues (`test_step51_timing_and_streaming.py`), library adapters & real mixed-club XI (`test_step52_library_pipeline.py`), journaled snapshot recovery & non-blocking analytics (`test_step53_recovery_and_analytics.py`).
