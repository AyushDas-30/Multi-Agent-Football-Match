# Release Validation & Research Evaluation (Steps 47–63)

**Validation date**: `2026-12-20`
**Hardware**: `Windows-11-10.0.26300-SP0`, Python `3.13.5`, `18` logical CPUs.
**Versions**: `engine_version=0.1.0`, `physics_config_version=2.0.0` (new matches; `1.0.0` preserved for old replays), `rule_config_version=1.0.0`, `torch=2.13.0`, `fastapi=0.162.0`, `starlette=1.6.0`, `anyio=4.15.0`, `httpx=0.28.1`, `pydantic=2.14.2`, `pandas=2.3.2`, `scipy=1.16.3`, `scikit-learn=1.8.0`.

---

## 1. Setup, Libraries, Datasets & Feature Coverage
- Core simulator, backend API, and PySide6 desktop studio run offline with zero paid commercial APIs.
- Local verified dataset: `data/processed/statsbomb_9_281/` (`1. Bundesliga 2023/2024`, 2 matches, 51 players, 7,553 events, 3 clubs, 3 GKs).
- Optional Python libraries (`soccerdata`, `statsbombpy`, `socceraction`, `kloppy`, `databallpy`) are **not installed** in this environment; lazy adapters in `player_model/ingestion/library_adapters.py` raise `OptionalLibraryUnavailableError` with explicit guidance.
- Full coverage matrix and gaps: [library_data_coverage.md](library_data_coverage.md) (`100.0%` on passes/shots/xG/dribbles/tackles/interceptions/pressures; `0.0%` on `xa`, `aerial_duels`, `rating_evidence_present`; `post_shot_xg` and continuous tracking speeds unavailable).

## 2. Caching, Recovery & Replay Versioning
- Dated snapshot caching, offline fallback, and `.activation_journal.json` rollback across all 5 active files verified at every write boundary (`test_step53_recovery_and_analytics.py`).
- Full-replay analytics reconstruction runs outside `session.lock` (`get_analytics()`).
- Versioned physics configs preserve old `1.0.0` replays (`experiments/results/step35_baseline_replay.json.gz`, `matched=True`) while new matches record `2.0.0` plus `player_skills` (fixing the Step 57 real mixed-club XI tick-120 replay bug).
- Replay finalization (`ReplayRecorder.finalize`) is non-mutating and safe when called repeatedly or immediately after manual substitutions (`test_step48_49_playback_and_sub_replay.py`).

## 3. Benchmarks & Performance (Steps 54–55)
See [step54_integrated_baseline.md](step54_integrated_baseline.md) and [step55_performance_report.md](step55_performance_report.md):
- `cProfile` 200 ticks (v2, sim-only): `5,454.1 ms` (`36.7 t/s`) → **`2,841.6 ms` (`70.4 t/s`, 1.92x speedup)**
- Single match (200 ticks, `tracemalloc` + verify): `14.0 t/s` → **`23.7 t/s` (`1.19x` RT, `2.86 MB` peak)**
- Batch sequential (`800` ticks, incl. verify): `43.8 t/s` → **`81.7 t/s` (1.86x)**
- Batch 2-worker parallel (`800` ticks, incl. verify): `66.0 t/s` → **`133.5 t/s` (2.02x, deterministic across workers)**
- Fresh Windows startup: `711.1–823.9 ms` headless, `2,170.4–2,921.5 ms` desktop (`torch_loaded=false`) | Desktop frame time: `mean=7.3 ms`, `p95=20.3 ms`
- **Unmet target:** Initial single-process `200 ticks/s` target remains unmet (`70.4 t/s` sim-only).

## 4. Full Matches, Realism & Player Behaviour (Steps 57–59)
- [step57_full_matches_report.md](step57_full_matches_report.md): `4/4` complete 90-minute-clock v2 matches (`1,802` ticks each, HT→2H→FT, real mixed XIs + manual subs) reached `full_time`, **`all_replays_matched=true`**, **`total_invalid_states=0`** (estimated `~25.6–41.0 min` for uncompressed `108,000`-tick 90-min real-time match).
- [step58_realism_report.md](step58_realism_report.md): Controlled v2 dribble/first-touch physics move in the right direction; discrepancies remain in low rule-based event rate (`1–4` passes / 20 s vs Bundesliga `2,156` passes across 2 matches), long lofted roll-out (`132–205 m`), and conservative GK depth (`0.4 m`).
- [step59_player_behaviour_report.md](step59_player_behaviour_report.md): Passing utility lifts `+0.1925` (`0.95` vs `0.40`); real-profile dribbling/first-touch behave monotonically (`Maximilian Mittelstädt` vs `Alejandro Grimaldo García`); identified `"shooting"` vs `"finishing"` key mismatch.

## 5. AI, Held-Out Validation & Supported Research Claim Level (Steps 60–61)
- **Model cards:** [models/xg/model_card.md](../models/xg/model_card.md), `experiments/results/step60_imitation_statsbomb_9_281/model_card.md`, `experiments/results/step60_mappo_scratch/model_card.md`, `experiments/results/step60_mappo_il_prior/model_card.md`.
- [step60_il_mappo_report.md](step60_il_mappo_report.md): `step60_il_v1` achieved `59.70%` held-out accuracy (`JSD=0.0007`, `NLL=0.7141`); MAPPO ran cleanly (`mean_return: 0.2644 → 0.2115`) but `behaviour_kl_coef=0.0` left scratch and IL-prior curves identical, and `FootballMultiAgentEnv` defaulted to `1.0.0` physics.
- [step61_heldout_validation_report.md](step61_heldout_validation_report.md): Leakage-free split (`3895292` train → `3895320` unseen) exposed small-sample xG under-prediction (`0.0638` mean xG vs `0.1600 ± 0.0733` observed, Brier `0.1651`) and `FWD` as worst IL role group (`NLL=0.8115`).
- **Highest verified research validation level: `Level 3 / 5`** (`Level 4` and `Level 5` remain **UNMET**).

## 6. Regression Checks & Known Issues
- Step 56 full suite (`pytest -q`, [step56_regression_report.md](step56_regression_report.md)): **`178 passed, 0 failed, 0 skipped, 2 warnings in 210.02s`**.
- Step 62 full desktop/real-data/outage/replay sweep: **`23 passed, 2 warnings in 29.48s`**.
- **Unresolved upstream warnings:** `StarletteDeprecationWarning` (`starlette 1.6.0` + `httpx 0.28.1`; `httpx2` absent) and `anyio.abc.BlockingPortal` `DeprecationWarning` (`starlette/testclient.py:53`, `anyio 4.15.0`).
- **Open limitations:** no second competition/season or continuous tracking data locally; live `soccerdata` scraping unverified offline; single-process `200 t/s` stretch target unmet; `"shooting"`/`"finishing"` key mismatch; MAPPO `behaviour_kl_coef=0.0` & env `1.0.0` default.
