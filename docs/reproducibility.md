# Reproducibility & Verification Guide (§16.1, §24.2, §25)

## Environment Setup

```powershell
python -m pip install -e ".[dev,data,ml,visualization,api,desktop]"
```

Optional RL wrappers (`gymnasium`, `pettingzoo`):

```powershell
python -m pip install -e ".[rl]"
```

## Exact CLI Pipeline

```powershell
# 1. Verify config parity, manifests, model cards, and replay determinism
python scripts/verify_reproducibility.py --json-out experiments/results/reproducibility_manifest.json

# 2. Data ingestion, profiles, and behavioural events (StatsBomb Open Data)
python -m player_model.ingestion --fetch --competition-id 9 --season-id 281 --max-matches 2
python -m player_model.profiles --inspect 40724
python -m player_model.behaviour --parquet --inspect 40724

# 3. Training & evaluation
python -m training.imitation --epochs 30 --seed 42
python -m training.evaluation --seeds 11 22 33 --max-ticks 600
python -m training.mappo --steps 64 --rollout-steps 16 --epochs 2 --out-dir experiments/results/mappo_baseline
python -m training.experiments

# 4. Interactive match, API, and PySide6 Desktop Studio (Screens 1-7)
python -m simulation.run_match --seed 42 --ticks 200 --verify-replay
python -m backend.main --port 8000
python -m visualization.desktop
```

## Required Reproducibility Metadata (§16.1, §24.2)

Every match replay and experiment manifest records:
- Random seed, `engine_version`, `schema_version`, `physics_config_version`, `rule_config_version`, and `dt_seconds`.
- Home/away lineups, `player_profile_versions`, `policy_versions`, `tactical_controller_versions`, and `dataset_provenance`.
- Tick-indexed actions, instructions, period transitions, and periodic canonical SHA-256 `WorldState` hashes.

## Claim Discipline (§25)

Only claim the highest tier supported by held-out multi-seed evaluation and zero validity/replay errors (currently verified in [research_experiments_report.md](../experiments/reports/research_experiments_report.md)).
