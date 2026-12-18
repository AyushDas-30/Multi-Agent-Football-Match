# Experiment Protocol (§20.4, §24.2, §24.4, §25)

All research comparisons are governed by [research_suite.yaml](../experiments/configs/research_suite.yaml) and executed via `python -m training.experiments`.

## 1. Frozen Pre-Test Rules

1. **Multi-Seed Evaluation Only**: Single matches are rejected (`seeds` length >= 2; default `[11, 22, 33]`). Report sample means and 95% Student-t confidence intervals.
2. **Leakage-Free Data Splits**:
   - Match holdouts (`E1`–`E7`): player statistics and behavioural fingerprints are conditioned solely on training matches (`split.train`) and evaluated against held-out matches (`split.test`).
   - Player holdouts (`E8`): players are disjointly partitioned (`split_behaviour_by_players` + `assert_disjoint_splits`).
3. **Simulation Validity Gate**: Every evaluated variant must preserve `illegal_possession_states == 0`, `boundary_violations == 0`, and `replay_mismatches == 0`.
4. **Frozen Realism & Fidelity Thresholds**: `shots` `[0, 40]`, `goals` `[0, 10]`, `pass_completion` `[0.25, 0.98]`, and `action_distribution_jsd <= 0.30`, requiring candidate divergence strictly below the `role_only_utility` baseline for §25 Level 3+ claims.

## 2. Controlled Matrix (E1–E8)

- **E1**: `role_only_utility` vs `full_utility` & `imitation` — tests player identity impact.
- **E2**: `rule_based` vs `full_utility` — tests multi-factor utility decision-making.
- **E3**: `full_utility` vs CTDE `mappo` — tests multi-agent RL impact on coordination & fidelity.
- **E4**: `full_utility` without vs with 20-tick `BasicTacticalController` — tests team guidance.
- **E5**: `stats_only_utility` vs `full_utility` & `imitation` — tests value of event behaviour data beyond season totals.
- **E6**: `fidelity_kl` vs `performance_goal` reward weights — measures the fidelity–performance trade-off.
- **E7**: `shared_base` vs `shared_role` vs `shared_player` MAPPO conditioning — tests role and player embeddings.
- **E8**: Seen train players vs held-out unseen players — tests cross-player generalization.
