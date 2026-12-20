# 22-Agent Football Simulation

Research-oriented and playable 2D multi-agent football simulation platform built according to [guide.md.md](guide.md.md).

## Current Status

Milestone 0–8, Section 23 Steps 1–25, and **Stabilisation, Calibration & Validation Steps 47–74** are implemented and verified (latest full suite: `190 passed, 0 failed, 0 skipped, 2 upstream warnings`; clean wheel install & CLI smoke checks passed). Highest verified research validation level: **`Level 3 / 5`** (see [beta_release_notes.md](docs/beta_release_notes.md) and [release_validation.md](docs/release_validation.md)).

Core modules:

- Canonical pitch coordinates and coordinate transformations (`simulation/coordinates.py`)
- Versioned simulation configuration schema and YAML/JSON loader (`simulation/config.py`, `configs/simulation_default.yaml`)
- Typed state, action, and event contracts (`simulation/player_state.py`, `simulation/ball_state.py`, `simulation/world_state.py`, `simulation/actions/schemas.py`, `simulation/events/schemas.py`)
- Pitch geometry, FIFA markings, goal mouths, and boundary containment (`simulation/pitch.py`)
- Baseline `4-3-3` / `4-4-2` formation templates, 22-player kick-off initialization, `TeamInstruction` contracts, spaced role/presser assignments, hysteresis mode adaptation, and 20-tick team tactical controllers (`tactics/`, `simulation/world_state.py`)
- Player movement, stamina, ball trajectory/friction/bounce, swept-contact/collision physics, goalkeeper saves, and authoritative possession resolution (`simulation/physics/`)
- Action validation, lifecycle tick state machine, and pass/shot/clear/dribble/goalkeeper execution (`simulation/actions/`)
- Whole-ball goal detection, throw-in/goal-kick/corner-kick/free-kick/penalty restarts, Law 11 offside, tackle/collision fouls & yellow/red cards, stoppage/halftime substitutions, and match clock/period transitions (`simulation/rules/`)
- Sight-filtered observations, bounded memory, role-aware action space, `RuleBasedPolicy`, `SimpleGoalkeeperPolicy`, player-conditioned `UtilityPolicy`, `ImitationPolicy`, discrete-masked `RLPolicy`, and 22-agent factories (`agents/`)
- Simultaneous snapshot observation, 4-tick player decision scheduling, 20-tick tactical review integration, and tick simulation engine (`simulation/engine.py`)
- Headless match execution CLI, reproducibility metadata, `.json`/`.json.gz` replay recording, periodic SHA-256 hashing, and divergence verification (`simulation/run_match.py`, `simulation/replay/`)
- Interactive and replay 2D Pygame viewer (`visualization/pygame_viewer/`), FastAPI REST/WebSocket backend (`backend/`), PySide6 Desktop Studio (`visualization/desktop/`) covering Screens 1–7 (Home, Teams, Lineup Builder, Tactical Setup, Match Viewer, Match Report/Analytics/Replay, and Research Dashboard), match analytics (`analytics/`: calibrated logistic xG/xA, heatmaps, passing networks, role-aware player ratings), and reproducibility verifier (`scripts/verify_reproducibility.py`)
- Complete §24.4 & Steps 52–74 reports: [architecture.md](docs/architecture.md), [data_sources.md](docs/data_sources.md), [library_data_coverage.md](docs/library_data_coverage.md), [player_profile_schema.md](docs/player_profile_schema.md), [action_space.md](docs/action_space.md), [reward_function.md](docs/reward_function.md), [simulation_rules.md](docs/simulation_rules.md), [api_reference.md](docs/api_reference.md), [experiment_protocol.md](docs/experiment_protocol.md), [reproducibility.md](docs/reproducibility.md), [step66_attribute_audit.md](docs/step66_attribute_audit.md), [step67_gameplay_report.md](docs/step67_gameplay_report.md), [step68_ball_calibration_report.md](docs/step68_ball_calibration_report.md), [step69_gk_defense_report.md](docs/step69_gk_defense_report.md), [step70_performance_report.md](docs/step70_performance_report.md), [step71_uncompressed_matches_report.md](docs/step71_uncompressed_matches_report.md), [step72_retrain_v2_1_report.md](docs/step72_retrain_v2_1_report.md), [step73_unseen_validation_report.md](docs/step73_unseen_validation_report.md), [beta_release_notes.md](docs/beta_release_notes.md), and [release_validation.md](docs/release_validation.md)
- **Model cards:** [logistic_xg_v1](models/xg/model_card.md), `experiments/results/step60_*/model_card.md`, `experiments/results/step72_imitation_statsbomb_9_281/model_card.md`, `experiments/results/step72_mappo_*_v2_1/model_card.md`
- Provider-agnostic player data ingestion, StatsBomb Open Data immutable fetcher, two-XI + GK validation, per-90 features, positional cohort percentiles, empirical shrinkage profiles, contextual behavioural event examples & fingerprints, match/temporal/player splits, Parquet export, conditioning vector extraction, PyTorch imitation training & checkpoints, multi-seed comparative behavioural fidelity & realism evaluation (including Utility AI vs MAPPO), CTDE simultaneous multi-agent env & §12 safeguard rewards, CTDE MAPPO parameter-shared actor-critic training & checkpoints, and controlled E1–E8 research experiment runner, tracking & protocol docs (`player_model/`, `training/`, `experiments/{configs,reports}/`, `docs/data_sources.md`, `docs/experiment_protocol.md`)

## Coordinate Convention

- **Pitch**: 105.0 m (`x in [0, 105]`) by 68.0 m (`y in [0, 68]`), origin `(0, 0)` at bottom-left.
- **Axes**: `+x` East (length), `+y` North (width), `height >= 0` vertically upward.
- **Angles**: radians in `[-pi, pi]`, counter-clockwise from `+x`.
- **Half-time swap**: Home defends `x = 0` and attacks `x = 105` in the first half; teams swap ends in the second half.

## Running Matches, Profiles, Viewer & Tests

```powershell
python -m simulation.run_match --seed 42 --ticks 200 --verify-replay
python -m visualization.pygame_viewer --seed 42
python -m backend.main --port 8000
python -m visualization.desktop
python -m player_model.ingestion --fetch --competition-id 9 --season-id 281 --max-matches 2
python -m player_model.profiles --inspect 40724
python -m player_model.behaviour --parquet --inspect 40724
python -m training.imitation --epochs 30 --seed 42
python -m training.evaluation --seeds 11 22 33 --max-ticks 600
python -m training.rollout --steps 40
python -m training.mappo --steps 64 --rollout-steps 16 --epochs 2 --out-dir experiments/results/mappo_baseline
python -m training.experiments
python scripts/verify_reproducibility.py --json-out experiments/results/reproducibility_manifest.json
pytest
```
