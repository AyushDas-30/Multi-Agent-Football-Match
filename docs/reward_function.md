# Reward Function Documentation (§12, §24.4)

Multi-agent rewards live in `training/rewards/schemas.py` (`RewardWeightsConfig`) and `training/rewards/calculator.py` (`RewardCalculator`).

## Design Safeguards (§12.5)

1. **Once-Per-Event Deduplication**: Each event reward is keyed by `event_id` so multi-tick actions never double-count.
2. **Decision-Frequency Invariance**: Step shaping scales by `elapsed_seconds` (`dt_seconds`) instead of raw tick count.
3. **Spam Prevention**: Rewards distinguish progressive/successful passes from backward/failed spam, require plausible shot quality, and penalize off-role drifting.
4. **Behavioural Fidelity KL Penalty**: `compute_behaviour_kl_penalty` penalizes divergence from conditioned player reference distributions during `E6` fidelity–performance trade-off runs.

## Components (`RewardComponentBreakdown`)

- Team & outcome terms: goals scored/conceded, match result, possession progress.
- Individual tactical terms: pass quality, shot quality, defensive tackles/interceptions, fouls/cards, spacing/role adherence.
- Fidelity regularization: configurable `kl_penalty_weight` comparing actor policy logits to player reference priors.
