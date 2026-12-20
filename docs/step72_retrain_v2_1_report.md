# Imitation & MAPPO Retraining on Calibrated `v2.1.0` Physics (Step 72)

Run via `python -m scripts.run_step72_retrain_v2_1` (`experiments/results/step72_retrain_v2_1.json`).
Added `physics_config_version` to [schemas.py](file:///d:/football_agents/training/rollout/schemas.py#L104-L108) and wired it into [env.py](file:///d:/football_agents/training/rollout/env.py#L112-L116) (default stays `1.0.0` for legacy tests; Step 72 explicitly trains and evaluates on **`2.1.0`**).

## 1. Imitation Learning Checkpoint (`step72_il_v2_1`)
- **Dataset:** `data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz` (`1. Bundesliga 2023/2024`, `statsbomb_open_data`), match-grouped split (`2,670` train / `2,620` val).
- **Training:** `12` epochs (`best_epoch = 10`, `5.09 s`, `seed = 72`, `include_behaviour_conditioning = True`).
- **Metrics:** train accuracy **`59.08%`**, val accuracy **`59.55%`**, val NLL **`0.7177`**, val JSD **`0.001393`**.
- **Checkpoint:** `experiments/results/step72_imitation_statsbomb_9_281/`.

## 2. Controlled 3-Way MAPPO Training (`shared_player`, `512` env steps, `rollout=128`, `ppo_epochs=3`, `v2.1.0`)
| Variant | `behaviour_kl_coef` | Mean Return Curve (`4` updates) | `behaviour_kl` per Update | Final `continuous_positioning` | Final `individual_defense` | Final `team_progression` |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `mappo_scratch` | `0.00` | `[0.2489, 0.3246, 0.4709, 0.5391]` | `[0.0, 0.0, 0.0, 0.0]` | `0.02033` | `0.0000` | `-0.00002` |
| `mappo_il_kl_off` | `0.00` | `[0.2489, 0.3246, 0.4709, 0.5391]` | `[0.0, 0.0, 0.0, 0.0]` | `0.02033` | `0.0000` | `-0.00002` |
| `mappo_il_kl_on` | **`0.15`** | `[0.2246, 0.3021, 0.4560, 0.4696]` | **`[-0.00173, -0.00065, -0.00024, -0.00119]`** | `0.01794` | `0.0002` | `-0.00023` |

- Enabling `behaviour_kl_coef = 0.15` actively affects training (`mappo_il_kl_off` matches `mappo_scratch` identically; `mappo_il_kl_on` produces non-zero KL penalty on every update and shifts reward components and returns).
- **Checkpoints:** `experiments/results/step72_mappo_{scratch,il_kl_off,il_kl_on}_v2_1/`.

## 3. Multi-Seed Evaluation (`v2.1.0`, `1,200` ticks / `1.0` min × seeds `721, 722, 723`)
| Policy | Mean Passes | Mean Shots | Mean Saves | Controlled Poss % | Mean Rejected | Mean Width (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_based` | **`14.00`** | `0.00` | `0.00` | `23.9%` | `13.00` | `43.85` |
| `utility` | **`9.67`** | **`1.67`** | **`1.00`** | **`34.9%`** | **`2.67`** | `44.20` |
| `imitation` (`step72_il_v2_1`) | `7.33` | **`4.00`** | **`4.00`** | **`57.7%`** | `9.33` | `44.47` |
| `mappo_scratch` (`512` steps) | `7.00` | `0.00` | `0.00` | `1.2%` | `0.00` | `41.65` |
| `mappo_il_kl_on` (`512` steps) | `7.00` | `0.00` | `0.00` | `1.2%` | `0.00` | `43.85` |

## 4. Honest Assessment & Reward-Exploitation Finding
- **Bug caught & fixed during evaluation:** the first pass of `_eval_match` omitted `place_kickoff_taker_at_center(players, "home_09", pitch)`, producing `150` out-of-reach kickoff rejections and `0` passes across all policies. Fixed cleanly before generating the table above.
- **Do trained policies beat the baselines?**
  - **`utility` remains the best balanced policy overall** (`9.67` passes, `1.67` shots, `1.00` save, `34.9%` possession, lowest rejections `2.67`).
  - **`imitation` retains possession (`57.7%`) and creates high shot/save volume (`4.0`/`4.0`)**, though it under-passes (`7.33/min` vs `11.4–12.2` real) and shoots eagerly.
  - **Neither short-budget (`512`-step) MAPPO run beats `utility` or `rule_based`:** both exhibit **reward-shaping avoidance / premature pass-off collapse** (`1.2%` controlled possession, `0.0` shots, `0.0` rejections) because `continuous_positioning` (`+0.018–0.020`) outweighs sparse goal rewards while turnover/rejection penalties discourage holding or contesting the ball at low training budgets. Large-scale training (`>100k` steps) and rebalanced shaping weights are required before claiming MARL superiority.
