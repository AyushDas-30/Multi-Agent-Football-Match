# Imitation Learning & MAPPO Expansion Report (Step 60)

Executed via `scripts/run_step60_il_and_mappo.py` using `torch 2.13.0` on CPU, with real local `data/processed/behaviour/statsbomb_9_281/behaviour_dataset.json.gz` (StatsBomb Open Data Public License, non-commercial research/educational use, `1. Bundesliga 2023/2024`, 2 matches).

## 1. Player-Conditioned Imitation Learning (`step60_il_v1`)
- **Checkpoint:** `experiments/results/step60_imitation_statsbomb_9_281/` (`imitation_model.pt`, `imitation_metadata.json`, `model_card.md`)
- **Match-grouped split (no match leakage):**
  - Train (`3895292`): `2,087` examples | Val (`3895320`): `2,010` examples | Best epoch: `9 / 12`
- **Metrics:**
  - Train: accuracy **`59.32%`**, macro-F1 `0.5259`, NLL `0.7057`, JSD `0.0014`, per-player JSD `0.0080`
  - Val: accuracy **`59.70%`**, macro-F1 `0.4098`, NLL `0.7141`, Brier `0.4931`, ECE `0.0222`, JSD **`0.0007`**, per-player JSD `0.0101`, pass-dir acc `0.460`, risk acc `0.602`
  - Conditioning ablation delta NLL: `+0.00035` on held-out match
  - Predicted vs empirical action mix (val): `pass 51.5% vs 53.5%`, `dribble 46.8% vs 44.4%`, `shoot 0.85% vs 1.24%`, `clear 0.93% vs 0.80%`

## 2. Controlled MAPPO Runs (`shared_player`, identical seed `60` & budget `256` steps)
- **Checkpoints:** `experiments/results/step60_mappo_scratch/` and `experiments/results/step60_mappo_il_prior/`
- **Curves (updates 1–4, 64 steps/update):**
  - `mean_return`: `0.2644 → 0.1946 → 0.2048 → 0.2115`
  - `value_loss`: `0.0040 → 0.0018 → 0.0012 → 0.0012`
  - `entropy`: `1.1589 → 1.1194 → 1.1182 → 1.1505`
  - `approx_kl`: `0.0080 → 0.0070 → 0.0062 → 0.0074`
- **Final reward components:** `continuous_positioning=0.02558`, `continuous_pressing=0.00023`, `team_progression=0.00007`, `behaviour_kl=0.0` (all other event components `0.0` in short 64-tick episodes).
- **Important findings:**
  1. `mappo_scratch` and `mappo_il_prior` produced **identical** training curves because `RewardWeightsConfig.behaviour_kl_coef` defaulted to `0.0` (`imitation_model` only regularizes MAPPO when `behaviour_kl_coef > 0`).
  2. `FootballMultiAgentEnv` defaulted to `physics_config_version=1.0.0` (`mappo_metadata.json`).

## 3. Controlled 200-Tick Policy Evaluation (`seed=601`, `physics_config_version=2.0.0`)
| Policy | Score | Passes | Shots | Goals | Restarts |
| --- | :---: | ---: | ---: | ---: | ---: |
| `rule_based` | 0–0 | 0 | 0 | 0 | 0 |
| `utility` | 0–0 | 0 | 0 | 0 | 0 |
| `imitation` | 0–0 | 0 | 0 | 0 | 0 |
| `mappo_il_prior` | 0–0 | 0 | 0 | 0 | 0 |
- Over a 10-second (`200`-tick) kickoff window, all 4 policies produced `0` completed pass/shot/restart events — longer multi-seed rollouts (`>= 1,800` ticks) plus active `behaviour_kl_coef > 0` are needed before claiming behavioural superiority over rule-based/utility baselines.
