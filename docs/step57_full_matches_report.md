# Complete 90-Minute Match Validation Report (Step 57)

Run via `python -m scripts.run_step57_full_matches` (`experiments/results/step57_full_matches.json`), using `physics_config_version=2.0.0` at 20 Hz (`nominal_half_seconds=45.0`, covering full kickoff → first half → half-time → second half → restarts → `FULL_TIME` at `90:00`).

## Summary
- **Matches executed:** `4` (`baseline 4-3-3 vs 4-4-2`, `baseline 4-4-2 vs 4-3-3`, two real `statsbomb_9_281` mixed-club XIs with manual second-half substitutions)
- **`all_reached_full_time`:** **`true`**
- **`all_replays_matched`:** **`true`** (after fixing the real `player_skills` replay bug discovered here!)
- **`total_invalid_states`:** **`0`** (zero boundary violations, zero illegal possession states)
- **Estimated uncompressed 90-minute match (`108,000` ticks @ 20 Hz, with `tracemalloc`):** `~41.0 min` per match at `~43.9 t/s` (`~25.6 min` without `tracemalloc` at `70.4 t/s`).

## Per-Match Results

| Match | Seed | Formations | Ticks | HT→2H→FT | Wall (s) | t/s | Peak MB | Score | Shots | Passes | Fouls | Subs | Restarts | Invalid | Replay |
| --- | ---: | --- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_433_vs_442_seed101` | 101 | `4-3-3` vs `4-4-2` | 1,802 | Yes | 38.16 | 47.2 | 48.09 | 0–0 | 1 | 4 | 0 | 0 | 2 | 0 | Pass |
| `baseline_442_vs_433_seed202` | 202 | `4-4-2` vs `4-3-3` | 1,802 | Yes | 41.03 | 43.9 | 48.50 | 0–0 | 2 | 5 | 0 | 0 | 2 | 0 | Pass |
| `real_mixed_xi_433_vs_433_with_subs_seed303` | 303 | `4-3-3` vs `4-3-3` | 1,802 | Yes | 44.16 | 40.8 | 49.15 | 0–0 | 0 | 8 | 0 | 2 | 1 | 0 | Pass |
| `real_mixed_xi_442_vs_442_with_subs_seed404` | 404 | `4-4-2` vs `4-4-2` | 1,802 | Yes | 41.41 | 43.5 | 48.45 | 0–0 | 1 | 5 | 0 | 2 | 3 | 0 | Pass |

## Real Bug Discovered & Fixed
- **Initial run (`task-3565`) failed replay on both real mixed-club XI matches** at tick `120` (before the tick-1000 substitutions) with `state_hash_mismatch`.
- **Root cause:** Live v2 matches derived `_player_skills` from `agent.profile.attributes`, whereas `create_replay_engine()` ran `ReplayActionAgent` without a `profile` and fell back to `default_skill=0.65`.
- **Fix:** Added optional `player_skills: dict[str, float]` to `ReproducibilityMetadata` (`simulation/replay/schemas.py`), included `_bench_agents` in `SimulationEngine._derive_player_skills()`, stamped `player_skills` in `MatchSessionManager.create_match()`, and passed it through `create_replay_engine()`. Re-running all 4 matches passed `4/4`.

## Gameplay Observations Carried Into Step 58
- Over 90 compressed seconds (`1,802` ticks), matches produced `4–8` passes, `0–2` shots, `0` goals, and `0` fouls — highlighting the low-event rate of rule-based agents inside compressed 90 s windows and the lack of fouling frequency in non-lunging baseline tackles.
