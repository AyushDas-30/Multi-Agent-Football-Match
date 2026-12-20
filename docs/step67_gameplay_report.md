# Passing Frequency, Possession & Attacking Intelligence (Step 67)

Run via `python -m scripts.run_step67_gameplay_calibration` (`experiments/results/step67_gameplay_calibration.json`).

## 1. Root Causes Identified from Tick-by-Tick Traces (`v2.0.0`, `seed=101`)
1. **`InterceptAction` `recovery_ticks=1` snail bug (`configs/simulation_default.yaml:80-83`, `simulation/config.py:178`):** Every alternating tick during interception entered `RECOVERING` with no `MovementCommand`, decelerating players back to `0 m/s` (effective chase speed **`0.125 m/s`**). Fixed in versioned `v2.1.0` via `v2_1_action_timings()` (`INTERCEPT.recovery_ticks = 0`).
2. **Stuck `IN_FLIGHT` balls after stopping:** Once a lofted pass bounced down and reached zero speed on the turf, `possession_state` remained `in_flight` indefinitely. Fixed in `v2.1.0` via `settle_in_flight_ball_to_free = True`.
3. **Kickoff forward sight-cone blind spot:** At `t=0`, the kickoff taker faced away from all 10 teammates, found zero `passing_lanes`, and kicked blindly backward to `target_player_id=None`. `RuleBasedPolicy._decide_restart()` now turns toward own half (`HoldAction(facing_direction=own_half_angle)`) until teammates enter its sight cone, then completes a targeted pass.
4. **Instant tick-1 low-value passing & tiny loose-ball radius:** Outfielders previously fired sideways/backward passes immediately upon receiving with zero incentive to carry into open space, and teammates ignored loose/incoming balls beyond `4.0 m`. `RuleBasedPolicy` now carries forward when unpressured with space (`nearest_def > 6.5 m`), lead-intercepts incoming balls within `10.5 m` (closest outfielder only), makes active `SUPPORT` forward runs, and tracks nearby opponents goal-side in `COVER`.
5. **Cached chase/save rejections on possession gain:** When an agent gained possession between decision ticks, its cached `InterceptAction`/`PressAction`/`TackleAction` or GK `CATCH`/`PARRY` kept firing for up to 3 ticks (`already_has_possession` / `ball_not_saveable`). Fixed in `v2.1.0` via `auto_cancel_chase_on_possession = True`.

## 2. Multi-Seed, Multi-Formation Comparison (`1,802` ticks / `1.50` sim min per match)
| Metric | StatsBomb Bundesliga Ref (`2` matches, `~180` min) | `v2.0.0` Mean (4 matchups) | `v2.1.0` Mean (4 matchups) | Change |
| --- | ---: | ---: | ---: | --- |
| Passes / sim min (combined) | `11.98` | `3.66` | **`12.99`** | **`3.55×`** |
| Shots / sim min (combined) | `0.30` | `0.00` | **`1.00`** | Zero → real shots |
| Est. pass completion % | `82.7%` | `51.9%` | **`65.8%`** | **`+13.9 pp`** |
| Controlled possession % | — | `3.3%` | **`32.2%`** | **`9.76×`** |
| Progressive passes (per `1.5` min) | — | `1.50` | **`7.50`** | **`5.0×`** |
| `action_rejected` mean | — | `5.00` | `19.00` | Higher contest rate (see notes) |
| Illegal possession states | `0` | `0` | **`0`** | Clean |
| Boundary violations | `0` | `0` | **`0`** | Clean |

### Per-Run `v2.1.0` Breakdown
| Seed | Matchup | Passes (`/min`) | Est. Cmp % | Prog. | Shots | Saves | Poss % (`H/A` ticks) | Rej. | Replay |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| 101 | `4-3-3 vs 4-4-2` | `18 (11.99)` | `61.1%` | `9` | `1` | `0` | `27.0% (204/282)` | `42` | `true` |
| 202 | `4-4-2 vs 4-3-3` | `17 (11.32)` | `70.6%` | `7` | `4` | `0` | `47.9% (429/434)` | `11` | `true` |
| 303 | `4-3-3 vs 4-3-3` | `30 (19.98)` | `70.0%` | `8` | `1` | `1` | `26.0% (63/406)` | `13` | `true` |
| 404 | `4-4-2 vs 4-4-2` | `13 (8.66)` | `61.5%` | `6` | `0` | `0` | `28.0% (333/171)` | `10` | `true` |

## 3. Tactical Difference Check (`seed=101`, `v2.1.0`)
- **`home SHORT vs away DIRECT`:** `20` passes (`13.32/min`), **`80.0%`** est. completion, `home=231 / away=452` ticks, `1` shot, `4` rejections.
- **`home DIRECT vs away SHORT`:** `14` passes (`9.32/min`), **`64.3%`** est. completion, `home=71 / away=483` ticks, `1` shot, `15` rejections.

## 4. Repeatability & Honest Limitations
- **Repeatability:** Re-running `v2.1.0` `seed=101` matched `final_state_hash` identically (`repeatability_check: true`), and all 4 `v2.1.0` replays plus `v2.0.0` `seed=101` verified bit-for-bit.
- **No forced goals/events:** Zero goals occurred in these `1.5`-minute windows; match play flows strictly from physics and agent decisions.
- **Open tuning notes:**
  - `shots/min` (`1.00`) is above the Bundesliga sample (`0.30/min`), indicating `RuleBasedPolicy` shooting range (`24–27 m`) is somewhat eager.
  - `action_rejected` averages `19.0` (elevated on `seed=101` at `42`, `10–13` on other runs) due to contested mid-preparation lifecycle cancellations in faster `v2.1.0` play.
  - Pass completion % (`65.8%`) still trails Bundesliga (`82.7%`) because static formation anchors and baseline passing risk leave room for Step 72 IL/MAPPO retraining.
  - Note: this calibration run began just before the Step 69 deep-defense block floor (`min_block_x`) was added in [tactics/roles.py](file:///d:/football_agents/tactics/roles.py).
