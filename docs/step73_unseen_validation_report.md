# Cross-League & Cross-Season Unseen Validation Report (Step 73)

Run via `python -m scripts.run_step73_unseen_validation` (`experiments/results/step73_unseen_validation.json`).
Training/calibration models remain strictly isolated on `statsbomb_9_281` matches `3895292` and `3895320` (`overlap_with_unseen_matches: false`).

## 1. Unseen Real Match Cohorts (StatsBomb Open Data, `23,453` events, `16,360` IL decisions, `169` shots)
| Cohort | Matches | Minutes | Passes/min | Pass Cmp % | Mean Pass (m) | Shots/min | Carries/min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. Bundesliga 2023/2024` (unseen) | `3895158` (Leverkusen vs Dortmund), `3895107` (Leverkusen vs Köln) | 187.8 | 12.13 | 84.5% | 16.03 | 0.32 | 10.05 |
| `Premier League 2015/2016` (unseen) | `3754217` (Chelsea vs Arsenal), `3754296` (Arsenal vs Man City) | 190.4 | 11.44 | 81.5% | 17.57 | 0.32 | 8.86 |
| `La Liga 2020/2021` (unseen) | `3773386` (Alavés vs Barcelona), `3773631` (Betis vs Barcelona) | 188.6 | 12.21 | 85.8% | 15.90 | 0.26 | 9.68 |

## 2. Out-of-Sample xG Calibration (`models/xg/logistic_xg_v1.json`)
| Cohort | Shots | Goals | Observed Goal Rate ± SE | Mean xG | Brier | Log Loss |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `1. Bundesliga 2023/2024` | 60 | 5 | `0.0833 ± 0.0357` | `0.0992` | `0.0565` | `0.2016` |
| `Premier League 2015/2016` | 60 | 4 | `0.0667 ± 0.0322` | `0.0769` | `0.0648` | `0.2488` |
| `La Liga 2020/2021` | 49 | 6 | `0.1224 ± 0.0468` | `0.1036` | `0.0874` | `0.3035` |

All three unseen cohorts fall within `±1 SE` of predicted `mean_xg`. Sample sizes (`49–60` shots) remain modest, so confidence intervals remain wide (`±3.2–4.7 pp`).

## 3. Out-of-Sample Imitation Action Prediction (`step72_imitation_statsbomb_9_281`)
| Cohort | Overall Acc ± SE (`n`) | Overall NLL | Overall JSD | `DEF` Acc (`n`) | `MID` Acc (`n`) | `FWD` Acc (`n`) | `GK` Acc (`n`) |
| --- | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `1. Bundesliga 2023/2024` | **`58.09% ± 0.66%`** (`5,639`) | `0.7393` | `0.001275` | `57.63%` (`2,472`) | `57.40%` (`2,330`) | `60.48%` (`553`) | `65.02%` (`284`) |
| `Premier League 2015/2016` | **`62.15% ± 0.67%`** (`5,313`) | `0.7336` | `0.004081` | `59.65%` (`1,873`) | `61.44%` (`1,884`) | `65.07%` (`1,342`) | `76.47%` (`214`) |
| `La Liga 2020/2021` | **`60.19% ± 0.67%`** (`5,408`) | `0.7145` | `0.001302` | `58.67%` (`1,852`) | `59.78%` (`2,284`) | `62.64%` (`1,017`) | `66.49%` (`255`) |

- Cross-league transfer preserves low action-distribution divergence (`JSD = 0.0013–0.0041`) and consistent accuracy (`58.1%–62.2%`).
- **Caveat (strictly disclosed):** Conditioning profiles on unseen cohorts were generated from each cohort's own events (`generate_player_profiles(bundle)`) because pre-match historical-season profiles were not archived for `2015/16` or `2020/21`; no labels or weights touched model training.

## 4. Reassessed Research Validation Level
- **Highest supported level: `Level 3 / 5`** (event-level cross-league & cross-season generalisation verified on small samples).
- **Level 4 NOT yet met:** requires large-scale (`>100k` env steps) coordinated MARL training across diverse opponents, full-match optical tracking calibration beyond the `0.96 s` Metrica sample, and strictly pre-match prior-season conditioning cutoffs.
- **Level 5 NOT yet met:** requires sustained statistically significant real-match player-style replication; accessible `2026/27` public ESPN feeds lack exact minutes, passes, xG, xA, dribbles, tackles, interceptions, and pressures.
- **Unavailable sources:** FBref/SoFIFA/Sofascore (`HTTP 403`), Understat (maintenance page), ClubElo (timeout), `socceraction`/`databallpy`/`soccerdata` (dependency conflicts on Python `3.13.5` / `numpy 2.3.2`).
