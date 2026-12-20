# Uncompressed 90-Minute Match Validation (Step 71)

Run via `python -m scripts.run_step71_uncompressed_matches` (`experiments/results/step71_uncompressed_matches.json`).
All 3 matches ran concurrently across 3 worker processes (`total_wall_time_s = 1,515.47 s`, `25m18s`) on **`PHYSICS_VERSION_V2_1 = "2.1.0"`** at `20 Hz` with `nominal_half_seconds = 2700.0` (`54,000` ticks/half, **`108,000`** regulation ticks/match).

## 1. Summary Table
| Match | Players / Subs | Final Score | HT / FT Tick | Sim Wall (`t/s`) | Replay Verify (`s`) | Replay Matched | Max Clock Err (`s`) | Illegal / Boundary |
| --- | --- | :---: | :---: | ---: | ---: | :---: | ---: | :---: |
| `baseline_433_short_vs_442_direct_seed711` | Baseline, no subs | **`1-2`** | `54,000 / 108,000` | `457.13 s` (**`236.3 t/s`**) | `846.49 s` | **`true`** | **`0.0`** | `0 / 0` |
| `real_2026_27_mixed_xi_442_vs_433_with_2subs_seed712` | Real `2026/27` mixed XIs, **2 manual subs** (`60k`, `84k`) | **`0-1`** | `54,000 / 108,000` | `515.57 s` (**`209.5 t/s`**) | `996.85 s` | **`true`** | **`0.0`** | `0 / 0` |
| `baseline_433_press_vs_433_lowblock_seed713` | Baseline, no subs | **`2-0`** | `54,000 / 108,000` | `489.55 s` (**`220.6 t/s`**) | `949.15 s` | **`true`** | **`0.0`** | `0 / 0` |

- **Totals:** `324,000 / 324,000` ticks replayed bit-for-bit (`all_full_time: true`, `all_replays_matched: true`, `0` illegal possession states, `0` boundary violations).
- **Analytics usability (sampled 1 Hz snapshots):** Half-time (`54k` ticks) **`130.5–144.8 ms`**; Full-time (`108k` ticks) **`276.1–310.4 ms`**.

## 2. Event Distributions & Comparison Against Historical References
| Match | Passes (`/min`) | Est. Pass Cmp % | Shots (`/min`) | Saves | Fouls / Cards | TI / GK / CK | Subs | Rej. | xG (`H / A`) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `seed711` (`4-3-3 SHORT` vs `4-4-2 DIRECT`) | `358 (3.98)` | `84.1%` | `48 (0.53)` | `15` | `1 / 1` | `5 / 0 / 5` | `0` | `152` | `0.174 / 0.289` |
| `seed712` (`2026/27` mixed XIs + 2 subs) | `191 (2.12)` | `89.0%` | `8 (0.09)` | `5` | `1 / 0` | `1 / 5 / 6` | `2` | `28` | `0.130 / 1.224` |
| `seed713` (`4-3-3 PRESS` vs `LOW`) | `192 (2.13)` | `74.0%` | `21 (0.23)` | `9` | `2 / 1` | `7 / 1 / 5` | `0` | `73` | `0.263 / 0.269` |
| **Real Ref (Step 73, 3 unseen leagues)** | **`11.44–12.21/min`** | **`81.5–85.8%`** | **`0.26–0.32/min`** | — | — | — | — | — | — |

## 3. Honest Findings & Late-Match Issues Discovered
1. **Late-match event-rate drop (`2.12–3.98/min` vs `12.99/min` in 1.5-min Step 67 windows):** Most goals and events occurred in the opening `20,000–40,000` ticks, followed by long low-event stretches. Investigating late-match restart/boundary stalls (throw-ins, goal kicks, corners, or contested corner traps) is a top follow-up item.
2. **Stamina recovered to `100.0 / 100.0 / 100.0` at full time across all 3 matches:** Together with the low late-match event rate, players recovered faster (`+0.8/s`) than intermittent movement drained (`-1.5/s`). Fatigue drain/recovery calibration needs adjustment alongside fixing the late-match lull.
3. **`peak_rss_mb` helper returned `0.0` in-process:** Windows 64-bit `ctypes` `GetProcessMemoryInfo` call lacked explicit `argtypes` (external `Get-Process` inspection of a single `108k`-tick `utility` worker recorded **`~892 MB`** peak working set).
4. **Replay verification slower than live simulation (`846–997 s` vs `457–516 s`):** `ReplayActionAgent` does not use Step 70's `PlayerAgent` non-decision fast path and adds periodic SHA-256 hashing.
5. **High-volume `offsides = 0`:** Offside triggering over full matches remains rare (unit-tested in `test_advanced_rules_and_substitutions.py`).
