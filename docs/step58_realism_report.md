# Football & Ball Movement Realism Validation (Step 58)

Run via `python -m scripts.run_step58_realism_validation` (`experiments/results/step58_realism_validation.json`).

## 1. Real Reference Distributions (`statsbomb_9_281`, 2 Bundesliga matches, 7,553 events)
- **Passes:** `2,156` total, **`82.7%`** completion, mean distance **`16.82 m`**, median **`13.70 m`**
- **Shots:** `54` total, mean distance **`15.69 m`**, mean xG **`0.121`**
- **Carries / Dribbles:** `1,777` carries, `50` take-ons

## 2. Controlled v2 Physics Scenarios (`physics_config_version=2.0.0`)
| Scenario | Stopping Dist (m) | Time (s) | Max Height (m) | Bounces |
| --- | ---: | ---: | ---: | ---: |
| Short ground pass (`12 m/s`) | 28.50 | 4.80 | 0.00 | 0 |
| Long lofted pass (`22 m/s, vz=6`) | 131.90 | 10.55 | 1.83 | 5 |
| Lofted shot (`30 m/s, vz=4.5`) | 204.76 | 12.00 | 1.03 | 5 |
- **Controlled dribble touch (6 m/s sprint):** high skill (`0.9`) = **`0.750 m`** vs low skill (`0.3`) = **`1.077 m`**
- **First-touch error (`16 m/s` ball):** high skill / low fatigue / open = **`0.642 m`** vs low skill / fatigued / pressured = **`1.945 m`**

## 3. Formation Shape & Spacing (400 ticks, 20 s @ 20 Hz)
| Seed | Matchup | Passes | Shots | Home W×D (m) | Away W×D (m) | GK Dist (m) |
| ---: | --- | ---: | ---: | :---: | :---: | :---: |
| 581 | `4-3-3` vs `4-4-2` | 1 | 0 | `43.83 × 39.72` | `43.85 × 23.84` | `3.09 / 0.40` |
| 582 | `4-4-2` vs `4-3-3` | 4 | 0 | `43.85 × 24.24` | `43.85 × 27.55` | `0.40 / 0.40` |

## 4. Discrepancies & Next Tuning Targets
- **Low event rate:** Rule-based agents generate `1–4` passes per 20 s (and `4–8` over 90 compressed seconds in Step 57) compared to ~`24` passes/min combined in the Bundesliga sample.
- **Unbounded high-speed roll-out:** Lofted passes/shots have long unbounded stopping distances (`132–205 m`) and `5` bounces — raising air drag / bounce damping is recommended for Phase 6 tuning.
- **Conservative GK positioning:** GKs stay at `0.4 m` off the goal line when not directly engaged; sweeper-keeper depth could be tuned using tracking data once available.
- **Missing tracking reference:** Continuous sprint speeds, repeated sprints, and true off-ball line height cannot be validated against event-only StatsBomb data.
