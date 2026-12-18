# Research Experiments Report (E1–E8)

- **Generated (UTC)**: `2026-12-18T08:21:40.879278+00:00`
- **Dataset**: 1. Bundesliga (2023/2024)
- **Held-Out Match IDs**: 3895320
- **Frozen Seeds**: `[11, 22, 33]` (multi-seed CI protocol)
- **Frozen Thresholds**: shots `0.0-40.0`, goals `0.0-10.0`, pass completion `0.25-0.98`, `max_action_jsd=0.3`
- **Highest Verified Claim Level (§25)**: `Level 3/5: Data-trained behaviour within realism bounds and lower divergence than role-only baseline`

---

## E1: Generic vs Player-Conditioned Agents

- **Research Question**: Does player identity conditioning improve behavioural fidelity?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Player conditioning reduced global action JSD by +0.3419 vs role-only baseline.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `role_only_utility` | 0.3543 | n/a | 0.00 | 0.000 | False | True |
| `full_utility` | 0.2296 | 0.3069 | 0.00 | 0.000 | False | True |
| `imitation` | 0.0124 | 0.1336 | 0.00 | 0.667 | True | True |

### Key Metrics
  - `role_only_action_jsd`: `0.3543`
  - `full_utility_action_jsd`: `0.2296`
  - `imitation_action_jsd`: `0.0124`
  - `best_identity_jsd_reduction`: `0.3419`

## E2: Rule-Based vs Utility AI

- **Research Question**: Does contextual multi-factor utility decision-making help over heuristics?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Utility AI lowered action JSD by +0.0543 vs RuleBasedPolicy.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `rule_based` | 0.2839 | 0.3069 | 0.00 | 0.500 | True | True |
| `full_utility` | 0.2296 | 0.3069 | 0.00 | 0.000 | False | True |

### Key Metrics
  - `rule_based_action_jsd`: `0.2839`
  - `utility_action_jsd`: `0.2296`
  - `jsd_improvement_over_rule_based`: `0.0543`
  - `utility_pass_completion`: `0.0`

## E3: Utility AI vs CTDE MAPPO

- **Research Question**: Does multi-agent RL learning change coordination, tactical stats, and fidelity?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Short-budget MAPPO achieved JSD=0.3447, pass_completion=0.333 vs Utility AI JSD=0.2296 and pass_completion=0.000.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `full_utility` | 0.2296 | 0.3069 | 0.00 | 0.000 | False | True |
| `mappo` | 0.3447 | 0.2357 | 0.00 | 0.333 | False | True |
| `mappo_training` | - | - | - | - | - | `updates=3, env_steps=48, policy_loss=-0.01101, value_loss=0.00692, entropy=1.18442, mean_step_reward=0.02962, mean_return=0.82274, checkpoint_dir=experiments\results\experiments_mappo\e3_baseline` |

### Key Metrics
  - `utility_action_jsd`: `0.2296`
  - `mappo_action_jsd`: `0.3447`
  - `utility_compactness_m`: `29.57`
  - `mappo_compactness_m`: `31.02`
  - `mappo_shots_per90`: `0.0`

## E4: No Controller vs Team Tactical Controllers

- **Research Question**: Does 20-tick team tactical guidance improve compactness, zone fidelity, or passing?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Team controllers changed team compactness from 29.42 m to 29.57 m and action JSD from 0.2839 to 0.2296.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `no_controller` | 0.2839 | 0.1781 | 0.00 | 0.000 | False | True |
| `with_controller` | 0.2296 | 0.3069 | 0.00 | 0.000 | False | True |

### Key Metrics
  - `compactness_no_controller_m`: `29.42`
  - `compactness_with_controller_m`: `29.57`
  - `action_jsd_no_controller`: `0.2839`
  - `action_jsd_with_controller`: `0.2296`
  - `pass_completion_delta`: `0.0`

## E5: Statistics-Only vs Statistics + Behavioural Event Data

- **Research Question**: Does event-level behavioural data improve player realism beyond season stats?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Event-trained behaviour changed action JSD by +0.3531 (and conditioned utility by +0.1359) vs stats-only utility.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `stats_only_utility` | 0.3654 | n/a | 0.00 | 0.000 | False | True |
| `full_utility` | 0.2296 | 0.3069 | 0.00 | 0.000 | False | True |
| `imitation` | 0.0124 | 0.1336 | 0.00 | 0.667 | True | True |

### Key Metrics
  - `stats_only_action_jsd`: `0.3654`
  - `stats_plus_behaviour_utility_jsd`: `0.2296`
  - `behaviour_imitation_jsd`: `0.0124`
  - `utility_ablation_delta_jsd`: `0.1359`
  - `imitation_gain_over_stats_only`: `0.3531`

## E6: Reward Balance Trade-Off (Fidelity KL vs Performance Goal)

- **Research Question**: What is the trade-off between reference KL fidelity shaping and outcome rewards?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Fidelity KL regime obtained JSD=0.0552 vs Performance Goal regime JSD=0.0819.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `fidelity_kl` | 0.0552 | 0.2357 | 0.00 | 0.000 | False | True |
| `performance_goal` | 0.0819 | 0.0074 | 0.00 | 0.778 | True | True |

### Key Metrics
  - `fidelity_kl_action_jsd`: `0.0552`
  - `performance_goal_action_jsd`: `0.0819`
  - `jsd_gap_perf_minus_kl`: `0.0267`
  - `fidelity_mean_step_reward`: `0.05145`
  - `performance_mean_step_reward`: `0.00711`

## E7: Shared Policy vs Role & Player Conditioning

- **Research Question**: Does role/player conditioning improve MAPPO policy differentiation and fidelity?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Tested SHARED_BASE (JSD=0.3447), SHARED_ROLE (JSD=0.0764), and SHARED_PLAYER (JSD=0.3447).

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `shared_base` | 0.3447 | 0.5855 | 0.00 | 0.333 | False | True |
| `shared_role` | 0.0764 | 0.5855 | 0.00 | 0.167 | False | True |
| `shared_player` | 0.3447 | 0.2357 | 0.00 | 0.333 | False | True |

### Key Metrics
  - `shared_base_action_jsd`: `0.3447`
  - `shared_role_action_jsd`: `0.0764`
  - `shared_player_action_jsd`: `0.3447`
  - `shared_role_mean_per_role_jsd`: `0.0914`

## E8: Seen Players vs Held-Out Unseen Players

- **Research Question**: Does the learned player-conditioned model generalize to unseen players?
- **All Validity Invariants Zero-Error**: `True`
- **Conclusion**: Disjoint unseen-player generalization achieved NLL=0.7283 (gap=+0.0207 vs seen) and simulated unseen JSD=0.0155.

| Arm | Action JSD | Pass Dir JSD | Shots/90 | Pass Comp | Realism Pass | Zero Errors |
|---|---|---|---|---|---|---|
| `seen_train_players` | 0.0177 | 0.1339 | 0.00 | 0.667 | True | True |
| `held_out_unseen_players` | 0.0155 | 0.1213 | 0.00 | 0.667 | True | True |

### Key Metrics
  - `seen_nll`: `0.7076`
  - `unseen_nll`: `0.7283`
  - `generalization_nll_gap`: `0.0207`
  - `seen_sim_jsd`: `0.0177`
  - `unseen_sim_jsd`: `0.0155`
