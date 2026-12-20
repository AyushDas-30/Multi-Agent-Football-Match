# Goalkeeper & Defensive Behaviour Evaluation (Step 69)

Run via `python -m scripts.run_step69_gk_defense_eval` (`experiments/results/step69_gk_defense_eval.json`).

## 1. Controlled Goalkeeper Scenarios (`v2.1.0`)
| Scenario | Result | Interpretation |
| --- | --- | --- |
| Open play, far ball (`x=68 m`), low line (`0.25`) + conservative GK (`pace=0.30, awr=0.30`) | `x = 6.32 m` | Holds deeper in the penalty area |
| Open play, far ball (`x=68 m`), high line (`0.85`) + sweeper GK (`pace=0.90, awr=0.90`) | `x = 11.96 m` | Sweeps **`+5.64 m`** higher behind the back line |
| 1v1 attacker inside box (`15, 36`, no covering defender) | `(4.20 m, 34.56 m)` | Closes angle off the goal line along the bisector |
| Cross / loose ball in 6-yard box (`4.8, 36.0`) | `positioning` | Advances aggressively to claim |
| Distribution (`BuildUpStyle.SHORT`) | `(18.0 m, 42.0 m)` | Plays safe short pass to open CB |
| Distribution (`BuildUpStyle.DIRECT`) | `(52.0 m, 28.0 m)` | Launches progressive pass to open ST |
| Moderate shot (`18 m/s`) | `catch` | Clean catch inside reach |
| Fast shot (`30 m/s`) | `parry` | Parries wide safely |

## 2. Controlled Defensive Block & Turnover Recovery Scenarios
| Scenario | Def. Line Mean `x` (m) | Team Width (m) | GK Anchor `x` (m) |
| --- | ---: | ---: | ---: |
| `low_line_0_25` (ball at `65 m`) | 15.34 | 35.83 | 7.90 |
| `high_line_0_80` (ball at `65 m`) | **26.34** | 35.83 | **11.20** |
| `low_compactness_0_20` (ball at `65 m`) | 16.70 | **38.48** | 9.40 |
| `high_compactness_0_90` (ball at `65 m`) | 25.19 | **32.29** | 9.40 |
| `turnover_recovery_ball_deep` (ball at `25 m`) | **9.37** | 35.83 | **5.50** |
| `turnover_ball_mid_opp` (ball at `65 m`) | 20.34 | 35.83 | 9.40 |

- **Bug fixed during Step 69:** Before adding the defensive-block floor in [tactics/roles.py](file:///d:/football_agents/tactics/roles.py), `turnover_recovery_ball_deep` pushed defenders back to `x = 1.50 m` (behind the GK anchor at `6.20 m`). The block floor now holds defenders at `9.37 m` ahead of the GK at `5.50 m`.

## 3. Multi-Seed Tactical Match Comparison (4 Matchups, 900 ticks / 45 s each)
| Metric | `v2.0.0` | `v2.1.0` | Delta |
| --- | ---: | ---: | ---: |
| Mean GK distance from goal (m) | 4.22 | **4.57** | `+0.35 m` |
| Mean team width (m) | 39.16 | **44.21** | `+5.05 m` |
| Mean team depth (m) | 32.92 | **35.45** | `+2.53 m` |
| Total passes (4 matches) | 12 | **35** | **`2.92×`** |
| Total shots (4 matches) | 0 | **3** | `+3` |
| Total saves (4 matches) | 0 | 0 | `0` |

*(Per-run details including `tackles`, `clearances`, and `action_rejected` are stored in `experiments/results/step69_gk_defense_eval.json`.)*

## 4. Tracking Reference Data Limits (`kloppy` Metrica)
- Verified sample (Step 64): Metrica Open Tracking `match_id=1`, **`24` frames @ `25 Hz` (`0.96 s`)**, `22` players + ball.
- Limits: `<1 s` of unlinked anonymous tracking data cannot statistically calibrate full-match GK sweeping distances, defensive block heights, or recovery sprint curves. Controlled tactical assertions and multi-seed simulation diagnostics are used instead until full open tracking matches are integrated.
