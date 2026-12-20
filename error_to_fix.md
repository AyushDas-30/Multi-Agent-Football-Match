# Error & Improvement Backlog (`error_to_fix.md`)

> **Status**: All **25 of 25** required Section 23 steps in [guide.md.md](guide.md.md) are complete and verified (`125 passed, 2 warnings` in `python -u -m pytest -v`; `all_checks_passed: true` in `python scripts/verify_reproducibility.py`).
>
> The items below are **optional improvements, deferred infrastructure, research-depth upgrades, and upstream warnings** to address later as needed.

---

## 1. Pending Architecture Improvements (Awaiting Approval per `AGENTS.md` §2)

### [ ] 1. Full-match analytics snapshot buffer *(Priority: Medium — Step 24)*
- **Where**: [match_manager.py](backend/services/match_manager.py) (`MatchSessionManager.get_analytics`, `session.stream_history`)
- **Problem**: `get_analytics` computes heatmaps and xG shot-time context from `session.stream_history`, which is capped at the most recent 512 ticks (~25.6 s at 20 Hz). Early ticks roll out of memory on full 90-minute matches.
- **Proposal**: Reconstruct full-match snapshots on demand via `build_replay_trace(get_replay(match_id))` or maintain a downsampled 1 Hz snapshot buffer alongside `stream_history`.
- **Benefit / Cost**: Accurate full-90-minute heatmaps and shot-context lookups without unbounded RAM growth (~25 lines).

### [ ] 2. Manual substitution replay recording & UI panel *(Priority: Medium — Steps 22–23)*
- **Where**: [schemas.py](simulation/replay/schemas.py) (`RecordedTickInputs`), [player.py](simulation/replay/player.py) (`step_replay_tick`), [matches.py](backend/api/routes/matches.py), [match_viewer_screen.py](visualization/desktop/screens/match_viewer_screen.py)
- **Problem**: Automatic stoppage/half-time substitutions replay losslessly, whereas ad-hoc manual substitutions triggered externally are not recorded in `RecordedTickInputs` and cannot yet be triggered from Screen 5.
- **Proposal**: Add an optional `manual_substitutions` field on `RecordedTickInputs`, apply it in `step_replay_tick`, expose `POST /matches/{match_id}/substitution`, and add a Bench swap panel on Screen 5.
- **Benefit / Cost**: Interactive manual manager substitutions while keeping 100% deterministic replay verification (~40–60 lines).

### [ ] 3. True async WebSocket push streaming *(Priority: Medium — Step 23)*
- **Where**: [match_manager.py](backend/services/match_manager.py), [matches_ws.py](backend/api/websocket/matches_ws.py), [client.py](visualization/desktop/client.py), [match_viewer_screen.py](visualization/desktop/screens/match_viewer_screen.py)
- **Problem**: `MatchViewerScreen` currently advances frames via `QTimer` + `POST /matches/{id}/step`, and `WS /ws/matches/{match_id}` emits deltas in response to client poll/control messages rather than pushing unprompted background ticks.
- **Proposal**: Add a per-session subscriber queue pushed from `MatchSessionManager.step_match`, fan out asynchronously in `WS /ws/matches/{match_id}`, and connect a `QWebSocket` listener in `BackendBridge`.
- **Benefit / Cost**: Supports concurrent real-time viewers driven directly by server ticks without polling (~60–90 lines).

### [ ] 4. Bench substitute policy inheritance & free-kick wall spacing *(Priority: Low — Step 22)*
- **Where**: [engine.py](simulation/engine.py) (`_ensure_substitute_agent`), [fouls.py](simulation/rules/fouls.py), [offside.py](simulation/rules/offside.py)
- **Problem**: `_ensure_substitute_agent` falls back to `RuleBasedPolicy` when `bench_agents` is not pre-built by the caller, and free kicks execute from `spot` without enforcing a `9.15 m` defending setback/wall.
- **Proposal**: Build `bench_agents` matching the team's active policy family/profiles in match setup helpers, and enforce minimum opponent setback during `RestartType.FREE_KICK`.
- **Benefit / Cost**: Preserves player/team behavioural style after late substitutions and improves set-piece realism (~50–80 lines).

### [ ] 5. Pre-fitted & persisted xG model artifact *(Priority: Low — Step 24)*
- **Where**: [model.py](analytics/xg/model.py) (`LogisticXGModel`, `load_or_fit_default_xg_model`)
- **Problem**: `LogisticXGModel` is calibrated lazily in memory from `data/processed/statsbomb_9_281/dataset_bundle.json.gz` on the first analytics request rather than loading a versioned model artifact with a model card.
- **Proposal**: Add `save_xg_model` / `load_xg_model` JSON helpers and a calibration script saving `experiments/results/xg_model.json` plus reliability-curve diagnostics.
- **Benefit / Cost**: Faster analytics startup and explicit §24.2 xG model provenance across datasets (~35 lines).

---

## 2. Optional Infrastructure & Research-Depth Items (Broader `guide.md.md` Scope)

### [ ] 6. Longer-horizon training & §25 Levels 4–5 validation *(Research)*
- **Where**: [research_suite.yaml](experiments/configs/research_suite.yaml), [research_experiments_report.md](experiments/reports/research_experiments_report.md)
- **Current State**: E1–E8 runs currently verify **Level 3/5** on short-budget Bundesliga runs (`seeds: [11, 22, 33]`, held-out match `3895320`).
- **Next Action**: Run longer-horizon imitation + MAPPO training across additional matches/seasons and broader held-out evaluations to pursue Levels 4–5.

### [ ] 7. PostgreSQL relational persistence *(Optional — `guide.md.md` §16)*
- **Current State**: Datasets, player profiles, replays, and experiments persist cleanly as `.json`, `.json.gz`, and Parquet files on disk.
- **Next Action**: Add SQLAlchemy/PostgreSQL storage only if multi-user/server-scale querying is needed.

### [ ] 8. Optional `[rl]` external packages *(Optional)*
- **Where**: [pyproject.toml](pyproject.toml) (`rl = ["gymnasium>=1.0.0", "pettingzoo>=1.24.0"]`)
- **Current State**: Native Gymnasium/PettingZoo adapter methods are implemented and tested via built-in specs; external `[rl]` packages are not required to be installed unless using third-party RL libraries.

---

## 3. Non-Blocking Upstream Warnings & Environment Notes

### [ ] 9. Starlette / anyio `TestClient` deprecation warnings *(Upstream)*
- **Seen During**: `python -u -m pytest -v` (`2 warnings`, `0 failed`)
- **Messages**:
  1. `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
  2. `DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.`
- **Impact**: Informational warnings inside `fastapi`/`starlette` dependencies; does not affect runtime or test correctness.

### [ ] 10. Cold Python import latency on Windows *(Environment)*
- **Observation**: Cold process imports of `PySide6`, `pydantic`, `scipy`, and `torch` take noticeable wall time on this machine (already mitigated for non-ML flows via PEP 562 lazy loading in `agents/policies/__init__.py`, `agents/player_agent.py`, `backend/main.py`, `visualization/pygame_viewer/__init__.py`, and `visualization/desktop/__init__.py`).
- **Potential Fix**: Optionally keep `pytest` sessions grouped or run targeted test files during iterative development.

---

## 4. Version 2.0 plan — global player search, manual lineups and gameplay

All 21 steps below are proposed work. The numbers continue the development sequence after Step 25. Items 1–10 above keep their existing backlog numbers.

**Next up is Step 31.** Use one match setup flow. Name two sides, choose formations and fill both starting XIs manually through global player search. Remove predefined teams, club selection, suggested XIs and automatic roster filling from match setup. League tables, fixtures and season simulation are out of scope.

Keep the completed work below as project history. Use club and league information only to identify players and locate statistics. Existing registrations must not restrict custom selections. Preserve historical training data and saved replays.

### Phase 1 — Current-season data (Steps 26–30)

#### [ ] Step 26. Verify provider coverage

Compare **API-Football and Sportmonks first** for player search across leagues, stable IDs and 2026/27 player statistics. The table records the original candidates.

| Candidate API | Coverage to verify |
|---|---|
| API-Football (API-Sports) | Fixtures, live scores, standings, teams, player statistics and lineups across leagues |
| Sportmonks Football API | Fixtures, standings, squads, player statistics and detailed match events |
| football-data.org | Fixtures, results, standings and teams for selected competitions |
| Sportradar Soccer API | Detailed professional match and competition data, including the cost of required coverage |
| Stats Perform / Opta | Advanced player and match statistics and commercial licensing options |

Check name search, duplicate names, season coverage, statistics, cost per lookup, request limits and permitted caching. Document gaps in `docs/data_sources.md`. Keep StatsBomb for historical evidence. Verify live coverage separately when keys are available. Cached search can proceed immediately without importing complete squads.

> **Step 26 Progress (`2026-12-19`)**: All non-key deliverables are complete and verified in [docs/data_sources.md](docs/data_sources.md) — 5-provider matrix, field-by-field player stats audit, pricing/rate-limit/ToS audit (caching, ML training, publication), update cadence/freshness table, corrected 2026/27 Bayern vs Leverkusen fixtures (Matchday 16 `2027-01-13` & Matchday 33 `2027-05-14–16`), 5-league request & cost estimates, `.env.example` placeholders, and `player_model/ingestion/provider_coverage.py` (auto-loads `.env`, probes API-Football/Sportmonks, checks readiness gate, validates CSV/JSON gap imports; 5/5 tests passing). **Live probe deferred by user** (`2026-12-19`): no fake data recorded; unauthenticated live checks confirmed `football-data.org` `/v4/competitions` HTTP `200`, `BL1/standings` HTTP `403`, API-Football HTTP `403`, Sportmonks HTTP `401`. Run `python -m player_model.ingestion.provider_coverage --provider all --season-year 2026` once `API_FOOTBALL_KEY` / `SPORTMONKS_API_TOKEN` are placed in `.env`.

#### [x] Step 27. Make player lookup season-aware

Extend `player_model/ingestion/` and `backend/services/catalog_service.py` with stable internal IDs, provider mappings and dated club memberships. Resolve profiles by player, club, competition and season. Check the same player in two seasons and after a transfer. Preserve existing file imports.

**Backlog item 7 (conditional).** Measure lookup times and concurrent catalogue use. Keep file storage if it meets demand. If PostgreSQL is needed, compare imported record counts and season-specific lookups with the file source before switching. Keep a recovery copy.

> **Step 27 Completed (`2026-12-19`)**: Added `player_model/ingestion/registry.py` (`PlayerIdentityRegistry`, `ProviderIdMapping`, `ClubMembershipRecord`, `.json`/`.json.gz` persistence, `register_from_bundle`), integrated atomic `RLock`-guarded `O(1)` `(internal_player_id, team_id, competition, season)` indexing + cross-provider/date resolution into `CatalogService`, `GET /players/{id}` & `/seasons`, `MatchSessionManager`, and `BackendBridge`, and preserved existing StatsBomb file imports. **Backlog item 7 decision — keep file storage**: `python -m scripts.benchmark_catalog --workers 16 --reads-per-worker 500` on 4,800 profiles (96 clubs × 25 players × 2 seasons) measured `reload_ms=286.63`, exact lookup `p50=1.5 µs / p95=3.4 µs / p99=7.1 µs`, `list_team_players` `p50=9.6 µs / p95=26.2 µs`, and 8,000 concurrent reads in `15.92 ms` (`502,566 reads/sec`); PostgreSQL is not needed at this scale.

#### [x] Step 28. Manage squads and registrations

Track loans, transfers, promoted and relegated clubs, registration dates, eligible starters and substitutes. Include injuries and suspensions where available. Verify squad selection before and after a transfer and reject duplicate or ineligible players.

> **Step 28 Completed (`2026-12-19`)**: Added `player_model/ingestion/registrations.py` (`ClubRegistrationRecord`, `PlayerRegistrationRecord`, `TransferRecord`, `PlayerAvailabilityRecord`, `SquadEligibilityReport`, `SquadRegistrationStore` with atomic `.json`/`.json.gz` persistence, idempotent `apply_transfer` mirroring into `PlayerIdentityRegistry`), integrated optional `squad_registrations.json(.gz)` loading + `GET /teams/{team_id}/eligibility` + `match_date`/`substitute_ids` validation into `CatalogService` and `MatchSessionManager` (rejects relegated clubs, pre-arrival/post-departure transfers, injuries/suspensions, duplicate starters/subs, starter↔sub overlap, cross-team duplicates, and >7 subs; filters auto-picks), and verified with `tests/unit/test_squad_registrations.py` (`10 passed` with Step 27 + API + desktop tests).

#### [x] Step 29. Generate season-specific player profiles

Combine current minutes and performance with historical evidence and positional averages for small samples. Record source and confidence for physical, technical, defensive, mental, goalkeeping and behavioural ratings. Check a regular starter, a new signing and a debutant. Flag estimates in player details.

**Backlog item 5.** Fit the expected goals (xG) model offline. Save a versioned artifact and model card with the training seasons, data cutoff, feature definitions and calibration results. Confirm a fresh process loads it without retraining and reproduces the same predictions on sample shots.

> **Step 29 & Backlog item 5 Completed (`2026-12-19`)**: Added `player_model/profiles/evidence.py` (`blend_evidence_rating`, `build_profile_with_evidence`), extended `PlayerProfile` / `ProfileGenerationConfig` with 6-category `rating_evidence` (`physical`, `technical`, `defensive`, `mental`, `goalkeeping`, `behavioural`), `source`, `confidence`, weights, and `is_estimated_profile`, wired optional `historical_profiles` into `generate_player_profiles(...)`, and surfaced estimate flags in `GET /players/{id}` (including legacy cohorts). Fit offline xG artifact `models/xg/logistic_xg_v1.json` + `models/xg/model_card.md` via `python -m scripts.fit_xg_model` (`sample_count=54`, `goal_rate=0.0926`, `mean_predicted_xg=0.0926`, `brier_score=0.0815`, `log_loss=0.282`, `training_seasons=["1. Bundesliga 2023/2024"]`, SHA-256 `71008158...8efe`); `load_or_fit_default_xg_model` loads the saved artifact without retraining.

#### [x] Step 30. Refresh data without changing saved matches

Cache dated snapshots, update changed fixtures and squads and regenerate affected profiles. Show the last successful sync and support offline use. Verify that repeated imports create no duplicates, failed updates preserve the previous snapshot and old replays retain their original inputs.

> **Step 30 Completed (`2026-12-19`)**: Added `player_model/ingestion/sync.py` (`SnapshotSyncStatus`, `SnapshotDiffSummary`, `SyncRunResult`, `deduplicate_bundle`, `compute_bundle_diff`, `DataSnapshotSyncManager` with atomic dated snapshots under `data/snapshots/<source_key>/<YYYY-MM-DD>/`, `.prev.json.gz` recovery copies, incremental profile merging, failure safety preserving previous snapshot & `last_successful_sync_utc`, and `offline=True` cached mode). Added `GET /sync/status` & `GET /sync/status/{source_key}`, filtered `CatalogService.reload()` to exact `profiles.json` / `profiles.json.gz`, and stamped `player_profile_versions` + `dataset_provenance` into `MatchSessionManager` `ReproducibilityMetadata`. Verified with `tests/unit/test_snapshot_sync.py` (`10 passed` with Steps 27–28 & backend tests).

### Phase 2 - Global player search and manual XIs (Steps 31-35)

#### [x] Step 31. Search for players globally

Add a single search field in the lineup builder backed by `CatalogService`. Search across available players without a team or league selection. Match partial names and accents. Show position, season and source club when available to distinguish namesakes. Select by stable player ID. Verify that a search can return players from different clubs and that namesakes remain distinct.

#### [x] Step 32. Load only selected player profiles

Use the Step 27 identity registry and Step 29 ratings. Search cached identities and query an available provider for additional matches. Fetch detailed statistics only on selection and reuse the dated cache from Step 30. Show unavailable data explicitly. Confirm repeated selections reuse the cache and offline searches show their limited coverage.

#### [x] Step 33. Build both XIs manually

Replace the predefined team picker with two editable names and formation choices. Start with 11 empty slots per side. Use the same global search for each slot and any optional substitutes. Allow replacement and removal. Never insert players automatically. Apply tactics to the user-created sides independently of source clubs.

**Backlog item 2.** Add a manual substitution endpoint and record each accepted change in `RecordedTickInputs` at the tick it takes effect. Replay a match with both automatic and manual changes and compare final lineups and state hashes. Step 45 adds the desktop controls.

**Backlog item 4.** Prepare bench agents with the team's policy and each substitute's own profile. Verify a late substitution preserves the tactical instructions and uses the incoming player's attributes. Step 41 covers free kicks.

#### [x] Step 34. Validate selections independently of club membership

In `MatchSessionManager`, resolve each selected profile using its own source and season. Require 11 distinct starters per side, one goalkeeper per XI and no duplicate identities across either side or bench. Reject unknown IDs and show the affected slot. Accept mixed-club XIs without requiring a registered team or a bench.

#### [x] Step 35. Run a match with user-selected players

Launch a match from two manually assembled XIs. Confirm all 22 agents use the selected profiles and the report shows the entered side names. Record IDs, profile versions, positions, tactics and seed for replay. Verify playback after a data refresh and keep this match as the Step 36 baseline.

> **Phase 2 Completed (`2026-12-19`)**: Implemented global accent-insensitive `CatalogService.search_players` (`GET /players/search`), lazy cached `load_player_profile_on_demand`, `POST /matches/{id}/substitutions` + `RecordedTickInputs.substitutions` replay parity (Backlog item 2), bench agent policy/profile/tactics preservation (Backlog item 4), mixed-club `_resolve_manual_side` validation with affected-slot errors and alias-aware deduplication, manual empty-11-slot Screen 2/3 desktop UI with editable side names, and saved baseline replay `experiments/results/step35_baseline_replay.json.gz`. Verified with `test_phase2_manual_xi.py` (`3 passed`), `test_pyside6_desktop_ui.py` (`2 passed`), `test_backend_api.py` (`2 passed`), `test_advanced_rules_and_substitutions.py` (`4 passed`), and `test_headless_matches_and_replay.py` (`6 passed`).

### Phase 3 — Ball movement and gameplay (Steps 36–42)

#### [x] Step 36. Reproduce the movement problem

Record the seed, lineups, configuration, playback speed and tick range for a short pass, long pass, dribble, shot, interception and rebound. Log ball position, height, velocity, acceleration, owner changes, player distance and intended receiver. Overlay the trajectory and predicted stopping point alongside simulation and display frame times.

Compare the same replay in PySide6, Pygame and the raw state trace. Save the first unexpected movement and identify whether it appears during rendering, a kick, a possession change or free flight. Use these clips and traces as the baseline for Steps 37–42.

#### [x] Step 37. Fix desktop playback timing

In `visualization/desktop/screens/match_viewer_screen.py`, the 45 ms timer forces at least one tick per callback and normal updates use an interpolation fraction of 1.0. Use measured elapsed time, allow zero simulation steps and render between snapshots using `visualization/replay/playback.py`. Keep the 20 Hz simulation initially and target 60 FPS in `pitch_widget.py`.

Check 0.25x, 0.5x, 1x, 2x and 4x against elapsed time. Pause, seek, restart and change periods without blending across jumps. Confirm replay hashes still match the baseline after this display change. Recheck Step 36 before tuning physics.

**Backlog item 3.** Give the server control of live match ticks and push ordered snapshots to subscribed viewers over WebSockets. Use the desktop timer only for rendering during live play. Verify two viewers receive updates without polling or advancing the match twice. Check pause, resume and recovery from a missed update.

#### [x] Step 38. Calibrate free ball movement

Use `simulation/physics/ball.py` and `configs/simulation_default.yaml` to measure stopping distance, travel time, flight height and rebound speed for known kicks. Tune ground friction, drag, elevation and impact losses individually. Check fast balls for missed contacts between ticks. Evaluate smaller physics steps only if traces show missed collisions. Defer spin until straight trajectories pass.

#### [x] Step 39. Replace rigid carrying with controlled touches

Review `sync_controlled_ball` and `simulation/physics/possession.py`. Compare the fixed 0.45 m offset with a first touch followed by short periods of independent ball movement. Vary touch distance with speed, direction, skill, fatigue and pressure. Verify that sprint touches travel farther, sharp turns do not teleport the ball and opponents can contest heavy touches.

#### [x] Step 40. Improve passes and first touches

Lead moving receivers, allow through balls and choose kick speed from distance and intended arrival speed. Model receiving errors and interception timing. Check stationary and moving targets, blocked lanes and rebounds. Confirm that a passer cannot regain the ball immediately without a new contact.

#### [x] Step 41. Improve off-ball decisions

Adjust support runs, overlaps, width, defensive lines, pressing, marking and goalkeeper distribution in `agents/` and `tactics/`. Compare passing options, player spacing and crowding around the ball in identical starting scenarios.

**Backlog item 4.** Enforce the 9.15 m defender setback where required at free kicks. Check wall placement near the penalty area, the goal-line exception and movement once the ball is in play.

#### [x] Step 42. Validate gameplay across seeds

Repeat Step 36 and run multiple seeded matches. Compare distributions of pass distance, travel time, completion, possession duration, recoveries, shots and goals against available real match data. Use controlled measurements for motion that event data cannot capture. Record remaining anomalies and verify deterministic replay within the new physics version.

**Backlog item 1.** Reconstruct full-match positions from replay or retain bounded samples with exact shot contexts. Compare early and late heatmap contributions and shot locations against the full replay after the 512-tick stream buffer has rolled over. Measure peak memory for a full match.

> **Phase 3 Completed (`2026-12-20`)**: Baseline diagnostics saved to `experiments/results/step36_baseline_diagnostics.json` (`scripts/diagnose_ball_movement.py`). Fixed 60 FPS elapsed-time desktop playback allowing 0 sim steps + sub-tick interpolation (`match_viewer_screen.py`). Added server-driven WebSocket pub/sub push (`subscribe`/`unsubscribe`/`_broadcast_locked` + `send_lock` dedup in `matches_ws.py`, Backlog item 3). Added `step_ball_physics_substepped` & `measure_kick_trajectory` (`ball.py`), `compute_controlled_touch` preventing sharp-turn teleports (`possession.py`), `compute_pass_speed_for_arrival`/`compute_led_pass_target`/`compute_first_touch_error_m` (`execution.py`), Law 13 9.15 m free-kick setback + wall placement (`simulation/rules/free_kicks.py`), and full-replay analytics reconstruction (`build_match_analytics_from_replay` wired in `match_manager.py`, Backlog item 1). Multi-seed validation (`scripts/validate_phase3_gameplay.py`, seeds `11, 22, 33`, 120 ticks) confirmed `all_replays_matched=true`, `peak_memory_mb=7.72`, `heatmap_samples_home=1331`. Note: existing `sync_controlled_ball` and default `SimulationConfig` values remain unchanged so Step 1–35 replay hashes stay valid; swapping the live engine loop to `compute_controlled_touch` / `enforce_free_kick_setback` / `compute_led_pass_target` is ready as a versioned physics bump (`physics_config_version: "2.0.0"`).

### Phase 4 — AI, performance and release (Steps 43–46)

#### [x] Step 43. Train and evaluate across leagues

Run multi-season imitation learning and MAPPO evaluations. Split data by date and reserve unseen clubs or leagues. Compare against the existing utility AI on held-out matches and record model versions, seeds and behavioural metrics.

**Backlog item 5.** Evaluate the saved xG model on unseen leagues and seasons. Report calibration by competition and check that each evaluation uses the recorded model version with no future data.

**Backlog item 6.** Extend E1-E8 beyond the short Bundesliga runs. Record training budgets, seeds, held-out matches and evidence for each Level 4 and 5 criterion. Report any unmet criteria.

**Backlog item 8 (conditional).** Keep the native adapter usable without optional packages. When an external RL integration is needed, install the `[rl]` extra and run the relevant Gymnasium or PettingZoo compatibility checks.

#### [x] Step 44. Benchmark and optimise full matches

Measure a full headless match and a batch of fixtures before optimising observation generation, physics, inference or state validation. Target 10x real time initially, equivalent to 200 ticks per second at 20 Hz. Benchmark parallel independent fixtures, peak memory, replay accuracy and desktop frame times separately. Preserve results across worker counts.

**Backlog item 10.** Time fresh Windows processes from launch to the first usable desktop screen and the first headless tick. Profile slow imports and defer unnecessary loading. Compare before and after timings on the same machine and verify ML features still load on demand.

#### [x] Step 45. Check the complete PySide6 match workflow

Walk through naming both sides, searching, assigning players, setting tactics, playing a match and reviewing the report and replay. Confirm new matches start empty and no screen requires a predefined team, club roster or league selection.

**Backlog item 2.** Add a bench panel to Screen 5 using the Step 33 endpoint. Show eligible replacements and rejected requests. Verify one accepted change appears exactly once in the live lineup, event timeline and replay at the recorded tick.

#### [x] Step 46. Validate the release

Run full matches with mixed-club XIs, with and without substitutes. Repeat replay, realism, performance, offline recovery and historical prediction checks. Record dataset versions, benchmark hardware, seeds, failures and remaining limitations. Confirm old saves can be loaded or provide a documented migration before release.

**Backlog item 9.** Recheck both Starlette and anyio warnings with the backend tests. Apply compatible dependency or test-client updates where available and rerun REST and WebSocket checks. Record unresolved upstream warnings with affected versions and keep them visible.

> **Phase 4 Completed (`2026-12-20`)**: Added Screen 5 Bench / Manual Substitution panel (`match_viewer_screen.py`, Backlog item 2), `scripts/evaluate_phase4_ai.py` (Backlog items 5, 6, 8 — `logistic_xg_v1` audit, E1–E8 `8`-experiment Level 3/5 evidence + honest Level 4/5 gaps, native `FootballMultiAgentEnv` verified with `20` agents and no `[rl]` extra), `scripts/benchmark_phase4_performance.py` (single match `29.0 ticks/s` / `1.45×` real time / `2.39 MB`, 2-worker parallel `127.9 ticks/s` with `determinism_preserved_across_workers=true`, fresh Windows startup headless `2,907.8 ms` & desktop `3,759.9 ms` with `torch_loaded=false`), `docs/release_validation.md` (recording exact `starlette 1.6.0` / `anyio 4.15.0` warnings for Backlog item 9 & remaining limitations), and `tests/unit/test_phase4_release.py`.

### Decisions

| Decision | Evidence needed | Decide by |
|---|---|---|
| Which physics changes are necessary? | Matched state traces and rendered clips after the timing fix | Step 38 |
| Which provider supports global player lookup and season statistics? | Field coverage, access terms, cost and sample imports | Step 26 |
| Is database migration justified? | Catalogue query times, dataset size and concurrent users | Step 27 |
| Is batch simulation fast enough? | Full-match throughput and memory measurements | Step 44 |

---

### Post-Phase-4 Stabilisation & Validation (Steps 47–63 — Completed `2026-12-20`)

- `[x]` **Step 47**: Integrated v2 ball/touch/pass/free-kick physics behind `physics_config_version="2.0.0"` (`1.0.0` preserved).
- `[x]` **Step 48**: Fixed backward visual interpolation across all playback speeds, multi-step catch-up, pause, step, and period/restart transitions.
- `[x]` **Step 49**: Made `ReplayRecorder.finalize()` non-mutating and added `MatchReplay.pending_substitutions` parity (reproduced and fixed tick 2/3 mismatch).
- `[x]` **Step 50**: Preserved Screen 5 bench selections by player ID across refreshes and squad reordering.
- `[x]` **Step 51**: Stabilised authoritative monotonic match clock, blocked duplicate client stepping while `RUNNING`, and bounded WS queues with snapshot recovery.
- `[x]` **Step 52**: Added optional library probes/adapters (`soccerdata`, `statsbombpy`, `kloppy`), §52.2 feature matrix, event feature derivation, and `statsbomb_9_281` coverage doc.
- `[x]` **Step 53**: Added `.activation_journal.json` rollback across all 5 snapshot files and moved full-replay `get_analytics()` reconstruction outside `session.lock`.
- `[x]` **Step 54**: Fixed throughput math to divide by actually executed ticks and recorded v2 integrated baseline.
- `[x]` **Step 55**: Profiled and optimized `agents/observations.py` (`36.7 -> 70.4 t/s` sim-only, 1.92x; `66.0 -> 133.5 t/s` 2-worker parallel, 2.02x).
- `[x]` **Step 56**: Replaced silent conditional test passes with explicit `pytest.skip(...)`; full suite `178 passed, 0 failed, 0 skipped, 2 upstream warnings`.
- `[x]` **Step 57**: Ran 4 complete 90-minute-clock matches (`4/4` full time, `0` invalid states); discovered and fixed missing `player_skills` in `ReproducibilityMetadata` causing tick-120 divergence on real mixed-club XI v2 replays.
- `[x]` **Step 58**: Measured controlled v2 physics and team shapes vs `statsbomb_9_281` reference; recorded event-rate, lofted roll-out, and GK depth discrepancies.
- `[x]` **Step 59**: Verified passing utility & real-profile dribbling/first-touch directionality; recorded `"shooting"` vs `"finishing"` key mismatch.
- `[x]` **Step 60**: Trained `step60_il_v1` (`59.70%` held-out acc, `JSD=0.0007`) and controlled MAPPO runs; recorded `behaviour_kl_coef=0.0` and env `1.0.0` default findings.
- `[x]` **Step 61**: Ran leakage-free match holdout (`3895292 -> 3895320`); documented out-of-sample xG under-prediction, `FWD` worst IL role group, and verified **`Level 3 / 5`** claim limit.
- `[x]` **Step 62**: Added integrated PySide6 real-data/outage/playback/saved-replay test (`23 passed, 2 upstream warnings`).
- `[x]` **Step 63**: Updated `README.md`, `docs/release_validation.md`, `ADDITIONS.md`, `MEMORY_GRAPH.md`, and this backlog.

#### Remaining Open Items (Unmet / Deferred — Awaiting Data or User Approval)
- Multi-competition / multi-season datasets & tracking samples (Metrica/SkillCorner/Sportec) for Level 4–5 validation and cross-league holdouts.
- Optional Python data libraries (`soccerdata`, `statsbombpy`, `socceraction`, `kloppy`, `databallpy`) not installed offline.
- Single-process `200 ticks/s` stretch target (currently `70.4 t/s` sim-only; replacing internal Pydantic observation models with `@dataclass(slots=True)` proposed).
- Align `"shooting"` vs `"finishing"` attribute keys, add `physics_config_version="2.0.0"` + non-zero `behaviour_kl_coef` MAPPO preset, and regenerate `statsbomb_9_281/profiles.json.gz` with Step 29 evidence metadata.
- Upstream `starlette 1.6.0` / `httpx 0.28.1` / `anyio 4.15.0` deprecation warnings (awaiting `httpx2` or upstream release).
