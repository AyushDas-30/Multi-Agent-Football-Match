# Unseen-Match & Competition Validation Report (Step 61)

Run via `python -m scripts.run_step61_heldout_validation` (`experiments/results/step61_heldout_validation.json`).

## 1. Leakage Control
- **Train match:** `3895292` (`30` train-only player profiles generated strictly from match `3895292` events/stats)
- **Held-out unseen match:** `3895320` (`0` held-out events used in profile normalization, behaviour lookup, or xG calibration)
- **Coverage gaps:** Only `1` competition (`1. Bundesliga`) and `1` season (`2023/2024`) are locally ingested; **cross-competition and cross-season holdouts are `UNVERIFIED`**.

## 2. Out-of-Sample xG Calibration (severe small-sample under-prediction exposed)
| Split / Subgroup | Shots | Goals | Obs Rate (±SE) | Mean xG | Brier | Log Loss |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| In-sample (`3895292`) | 29 | 1 | `0.0345 ± 0.0339` | `0.0352` | `0.0290` | `0.1071` |
| **Held-out (`3895320`)** | **25** | **4** | **`0.1600 ± 0.0733`** | **`0.0638`** | **`0.1651`** | **`0.6259`** |
| Held-out: `under_pressure` | 4 | 1 | `0.2500 ± 0.2165` | `0.0261` | `0.2087` | `0.6165` |
| Held-out: `unpressured` | 21 | 3 | `0.1429 ± 0.0764` | `0.0710` | `0.1568` | `0.6277` |
| Held-out: `header` | 1 | 0 | `0.0000 ± 0.0000` | `0.0789` | `0.0062` | `0.0822` |
| Held-out: `footed_or_other` | 24 | 4 | `0.1667 ± 0.0761` | `0.0632` | `0.1717` | `0.6486` |

## 3. Held-Out Imitation Model by Role Group (`3895320`, train-only profiles)
| Role Group | n | Accuracy | Macro-F1 | NLL | JSD |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 2,010 | **`59.80%`** | — | `0.7125` | `0.00088` |
| `GK` | 143 | `61.54%` | `0.5862` | `0.6752` | `0.00399` |
| `DEF` | 885 | `60.56%` | `0.4540` | `0.6942` | `0.00022` |
| `MID` | 809 | `59.21%` | `0.2792` | `0.7179` | `0.00134` |
| **`FWD` (worst NLL)** | 173 | `57.23%` | `0.2927` | **`0.8115`** | `0.01092` |

## 4. Held-Out Match Reference (`3895320`)
- `1,076` passes (`81.6%` completion), `25` shots, `4` goals.

## 5. Highest Supported Research Validation Level
- **Supported level: `Level 3 / 5`**
  - **Level 1 (Stats-driven simulation):** MET
  - **Level 2 (Player-conditioned behaviour):** MET (Step 59 & E1)
  - **Level 3 (Data-trained held-out behaviour):** MET (`step60_il_v1` evaluated strictly on unseen match `3895320`)
  - **Level 4 (Coordinated MARL):** **UNMET** (MAPPO trains cleanly but Step 60 had `behaviour_kl_coef=0.0` and zero event lift vs baseline)
  - **Level 5 (Validated player-style replication):** **UNMET** (only 2 matches / 1 competition / 1 season / 0 tracking datasets locally; small-sample xG under-predicts held-out goals)
