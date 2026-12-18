# 22-Agent Football Simulation

Research-oriented and playable 2D multi-agent football simulation platform built according to [guide.md.md](guide.md.md).

## Current Status

Milestone 0–8 and **all Section 23 Steps 1–25** (coordinate system, typed state schemas, pitch geometry, 22-player formation setup, movement/ball/collision/goalkeeper physics, possession resolution, pass/shot/goalkeeper actions, goal/boundary/clock/offside/fouls/cards/penalties/substitution rules, sight-filtered observations, 22 baseline agents, simultaneous engine loop, scheduled team tactical controllers with hysteresis, headless match execution & deterministic replay verification, 2D Pygame match visualization with 60 FPS sub-tick interpolation, legal real player data ingestion & coverage validation, season-specific player profile generation with positional shrinkage, player-conditioned utility AI & profile-aware tactics, contextual behavioural event extraction & splits, PyTorch behavioural imitation models & policy/prior integration, multi-seed behavioural fidelity & realism evaluation, PettingZoo-compatible simultaneous multi-agent API with modular §12 rewards & rollout benchmarking, CTDE parameter-shared MAPPO training/execution, controlled research experiments E1–E8 with automated tracking & Markdown reporting, advanced football rules & substitutions, FastAPI REST/WebSocket backend + PySide6 desktop interface Screens 1–7, §15 match analytics xG/xA/heatmaps/passing networks/ratings, and full §24.4 documentation & reproducibility packaging) are implemented:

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
- Complete §24.4 documentation suite: [architecture.md](docs/architecture.md), [data_sources.md](docs/data_sources.md), [player_profile_schema.md](docs/player_profile_schema.md), [action_space.md](docs/action_space.md), [reward_function.md](docs/reward_function.md), [simulation_rules.md](docs/simulation_rules.md), [api_reference.md](docs/api_reference.md), [experiment_protocol.md](docs/experiment_protocol.md), and [reproducibility.md](docs/reproducibility.md)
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
