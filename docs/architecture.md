# Architecture Overview (Milestone 0 / Step 1)

## 1. Coordinate Convention

All simulation modules, agent observations, tactical controllers, analytics, and renderers share the canonical convention in `simulation/coordinates.py`:

- **Dimensions**: `105.0 m` along `x` by `68.0 m` along `y`.
- **Origin**: `(0.0, 0.0)` at the bottom-left corner (Cartesian).
- **Axes**: `+x` points East, `+y` points North, `height` (`z`) points vertically upward (`>= 0.0 m`).
- **Angles**: `[-pi, pi]` radians, counter-clockwise from `+x` (`0` = East, `+pi/2` = North).
- **Attacking Direction**: Home attacks `+x` (`x = 105.0`) in `FIRST_HALF` and swaps ends to attack `-x` (`x = 0.0`) in `SECOND_HALF`.
- **Attacking-Frame Transform**: `world_to_attacking_frame` applies a 180-degree rotation around `(52.5, 34.0)` when attacking `-x` so left/right wing chirality is preserved.

## 2. Typed State Contracts (Pydantic v2)

All contracts use immutable (`frozen=True`, `extra="forbid"`) Pydantic v2 models:

- `PlayerState` (`simulation/player_state.py`): position, velocity, facing angle, stamina, movement constraints, tick-based `ActionLifecycleState`, availability, and `GoalkeeperState` (for `GK` only). Possession ownership is omitted here and derived from `BallState`.
- `BallState` (`simulation/ball_state.py`): 3D position and velocity, optional spin, authoritative `BallPossessionState` (`controlled`, `in_flight`, `free`, `contested`, `dead`), `owner_id` (enforced present iff `controlled`), separate `last_touch_player_id`/`last_touch_team_id`, and `ActionOrigin`.
- `WorldState` (`simulation/world_state.py`): match clock, `MatchPlayPhase` (`kick_off`, `live`, `stoppage`, `restart`, `full_time`), `RestartState`, score, team sides, ball, and up to 22 players. Exposes derived `player_has_ball(player_id)` and `ball_owner_id`.
- `Action` (`simulation/actions/schemas.py`): discriminated union of the 10 Section 9.4 actions plus `ActionLifecycleState` (preparation/execution/recovery ticks, voluntary cancellation only during preparation).
- `MatchEvent` (`simulation/events/schemas.py`): immutable event record with tick, match time, period, positions, outcome, related events, and rejection reason.
- `SimulationConfig` (`simulation/config.py`): versioned pitch, timing, physics, and per-action lifecycle tick configuration.

## 3. Pitch Geometry & 22-Player Initialization (Step 2)

- `Pitch` (`simulation/pitch.py`): builds `GoalMouth` openings (`7.32 m` wide × `2.44 m` high), penalty boxes (`16.5 m × 40.32 m`), goal areas (`5.5 m × 18.32 m`), penalty spots (`11.0 m`), and center circle (`9.15 m`) from `PitchConfig`, and provides team-aware attacking/defending queries plus boundary clamping.
- `tactics/formations.py`: defines `4-3-3` and `4-4-2` templates in a normalized attacking-right own-half frame and creates 22 `PlayerState` instances positioned symmetrically in their own halves outside the center circle.
- `clamp_player_to_pitch` and `create_kickoff_world_state` (`simulation/world_state.py`): enforce pitch containment with player-radius margins and validate kick-off legality across all 22 players.

## 4. Movement, Ball, Collision & Possession Physics (Steps 3–4)

- `simulation/physics/movement.py`: updates heading limited by `max_turn_rate_radps * dt`, velocity bounded by `max_acceleration_mps2 * dt` / `max_deceleration_mps2 * dt`, caps speed to stamina-scaled `effective_max_speed`, clamps players to pitch boundaries, and updates stamina.
- `simulation/physics/ball.py`: locks controlled ball to owner (`sync_controlled_ball`), decelerates ground rolling linearly to zero via `ball_ground_friction_mps2 * dt`, and integrates airborne drag, gravity, sub-step ground bounce (`bounce_coefficient`), and settle cutoff (`min_bounce_speed_mps`).
- `simulation/physics/collisions.py`: resolves player-player overlaps deterministically in sorted `player_id` order (removing inward relative normal velocity) and computes exact `swept_circle_contact_time` and `swept_ball_player_contact_time`.
- `simulation/physics/possession.py`: resolves live-ball contacts in ascending time of impact (recomputing trajectories on deflection), breaks exact ties by shortest reach distance then deterministic SHA-256 seeded draw over sorted IDs, awards `CONTROLLED` only below `first_touch_speed_limit_mps`, transitions opposing overlaps on a controlled ball to `CONTESTED`, and respects kick origin cooldown.

## 5. Action Validation & Execution (Step 5)

- `simulation/actions/validation.py`: enforces §13.8 availability, role permissions, lifecycle locking, match-phase setup/restart legality, possession & reach checks, target bounds/team checks, and restart kick conflicts, emitting `ACTION_REJECTED` events with reasons.
- `simulation/actions/execution.py`: runs §9.4 preparation/execution/recovery lifecycles (voluntary cancellation only in `PREPARING`, eligibility recheck at execution, single kick application, stoppage clearing), launches ground/through/lofted passes, shots, and clearances into `IN_FLIGHT`, transitions `KICK_OFF`/`RESTART` to `LIVE` on valid kicks, and maps locomotion/dribble/hold/press/intercept actions to `MovementCommand`.

## 6. Goals, Boundaries & Match Clock Rules (Step 6)

- `simulation/rules/goals.py`: detects whole-ball segment crossing across the goal line (`x >= length + ball_radius` or `x <= -ball_radius`), inside the posts and below the bar, before any boundary reset, incrementing score and emitting a single `GOAL` event with conceding-team `KICK_OFF` stoppage.
- `simulation/rules/boundaries.py`: classifies earliest live boundary exit (`THROW_IN`, `GOAL_KICK`, `CORNER_KICK`) from crossing location and `last_touch_team_id`, records `RestartState` (team, spot, taker), prevents duplicate events per stoppage, and activates `STOPPAGE -> RESTART / KICK_OFF`.
- `simulation/rules/periods.py`: advances simulation time and match clock independently, tracks stoppage time, overrides pending restarts at period end (`FIRST_HALF -> HALF_TIME -> SECOND_HALF -> FULL_TIME`), and treats `FULL_TIME` as terminal.

## 7. Goalkeeper Modelling (Step 7)

- `simulation/physics/goalkeeper.py`: resolves swept goalkeeper catches and parries (`goalkeeper_reach_radius_m`, `goalkeeper_reach_height_m`, `goalkeeper_catch_speed_limit_mps`), sets dive recovery ticks (`is_diving`, `dive_ticks_remaining`), decrements dive recovery, and launches `DISTRIBUTION` passes.
- `agents/policies/goalkeeper.py`: `SimpleGoalkeeperPolicy` tracks angle-bisector goal positioning, executes sweeper-keeper pickups inside the box, catches moderate shots, parries fast shots wide, and distributes to open teammates or takes goal kicks.

## 8. 22 Baseline Agents, Observations & Bounded Memory (Step 8)

- `agents/observations.py`: filters `WorldState` snapshots by `sight_range_m` and `sight_half_angle_rad`, retaining cached last sightings (`is_stale=True`) until `memory_expiry_ticks`, and computes `nearby_defenders`, `passing_lanes`, and `interception_risk` strictly from filtered observations so unseen opponents never affect observations.
- `agents/memory.py`: maintains bounded `AgentMemory` (recent action outcomes, sighting cache, fatigue, assignment).
- `agents/base.py`, `agents/player_agent.py`, `agents/policies/rule_based.py`, and `tactics/instructions.py`: implement the `BasePlayerAgent` (`observe`, `decide`, `update_memory`) interface, `TeamInstruction` contract, Stage-1 `RuleBasedPolicy` (formation anchors, passing, shooting, dribbling, pressing, and GK delegation), and `create_baseline_agents` for all 22 players.

## 9. Simultaneous Action Collection & Simulation Engine (Step 9)

- `simulation/engine.py`: `SimulationEngine` orchestrates the §13.5–§13.6 sequence: immutable snapshot creation, tactical instruction review, simultaneous observation generation for all active agents, scheduled decision collection (`player_decision_interval_ticks = 4`, continuing non-kick locomotion between decisions without repeating kicks), deterministic validation, lifecycle execution, movement/stamina/ball/collision/possession physics, goal/boundary/clock rules, and bounded memory updates.

## 10. Team Tactical Controllers & Hysteresis (Step 10)

- `tactics/roles.py`: assigns formation anchors shifted relative to the ball and phase of play, selects a single defending `PRESSER` by minimum arrival time, assigns `COVER`/`SUPPORT`/`HOLD_SHAPE` duties to other outfielders, and enforces minimum outfield anchor spacing (`>= 7.0 m`).
- `tactics/adaptation.py`: computes bounded team urgency (`[-1, 1]`) and updates `TacticalMode` (`BALANCED`, `HIGH_PRESS`, `LOW_BLOCK`) using distinct entry/exit hysteresis thresholds and `min_hold_ticks`, deriving shifted `TeamInstruction` parameters.
- `tactics/controller.py` & `agents/policies/rule_based.py`: `BasicTacticalController` runs reviews every `tactical_review_interval_ticks = 20` (`tick % 20 == 0`), reuses cached instructions on intermediate ticks, and feeds role assignments into `RuleBasedPolicy` without micromanaging individual coordinates.

## 11. Headless Match Execution & Deterministic Replay (Step 11)

- `simulation/replay/`: records `ReproducibilityMetadata` (§16.1), tick-indexed decided actions, changed team instructions, external second-half kick-off transitions (`prepare_second_half_world`), emitted events, and periodic SHA-256 `WorldState` hashes (`hash_world_state`), persists `.json`/`.json.gz` bundles, and verifies exact reproduction reporting `first_divergent_tick` (`replay_recorded_match`).
- `simulation/run_match.py`: provides `setup_match_engine`, `run_headless_match`, and the `python -m simulation.run_match` CLI to execute deterministic two-half matches (`FIRST_HALF -> HALF_TIME -> SECOND_HALF -> FULL_TIME`), compute summary metrics and zero-violation checks (`boundary_violations`, `illegal_possession_states`), and optionally verify replays.

## 12. 2D Visualization, Playback Interpolation & Replay (Steps 12–13)

- `visualization/replay/playback.py`: implements `PlaybackController` (pause/resume and speed scaling across `0.25x–4.0x` decoupled from render FPS per §24.3), `build_replay_trace` (stepping `MatchReplay` inputs through `SimulationEngine` so the backend stays authoritative per §17.3), and display-only 60 FPS sub-tick interpolation (`interpolate_world_for_display`) bounded to at most one tick of display delay and automatically reset on seeks, restarts, period transitions, or teleport jumps (`is_continuous_display_transition`).
- `visualization/pygame_viewer/`: separates Cartesian `PitchTransform` projection (`projection.py`) and `HudSnapshot` formatting (`hud.py`) from `PygameMatchRenderer` (`renderer.py`, drawing pitch markings, goals, 22 players with possession ring & headings, airborne-scaled ball, HUD, and event timeline) and the live/replay CLI (`app.py`, `python -m visualization.pygame_viewer`).

## 13. Real Player Data Ingestion & Validation (Step 13)

- `player_model/ingestion/`: defines canonical `DataProvenance`, `PlayerIdentityRecord`, `RawSeasonStatsRecord`, `IngestedEventRecord`, `IngestedMatchRecord`, and `IngestedDatasetBundle` contracts (`schemas.py`), a provider-agnostic `PlayerDataProvider` protocol (`provider.py`), the `StatsBombOpenDataProvider` and checksum-manifest immutable downloader (`statsbomb.py`), and separated `.json.gz` processed bundle storage (`storage.py`, `python -m player_model.ingestion`).
- `player_model/validation/coverage.py` & `docs/data_sources.md`: enforce two complete starting XIs including goalkeepers, validate required fields while preserving missing optional stats as `None`, reject synthetic test fixtures when `require_real_data=True`, and maintain the §24.4 source/license register.

## 14. Season-Specific Player Profiles & Normalization (Step 14)

- `player_model/features/per90.py`: derives normalized per-90 rates, completion/accuracy/contextual pass ratios, and explicit `missing_fields` markers (`PlayerFeatureRow`), plus disjoint match-level splitting (`split_bundle_by_matches`) preventing held-out match leakage (§7.5, §7.7).
- `player_model/normalization/percentiles.py`: normalizes features within `(competition, role_group)` cohorts (`GK`, `DEF`, `MID`, `FWD`) with explicit small-cohort fallback context and applies the §7.6 shrinkage formula `0.5 + n/(n+k) * (p - 0.5)`.
- `player_model/profiles/`: builds, validates, persists (`.json.gz` + `cohort_index.json` under `data/profiles/`), and inspects `PlayerProfile` objects (`schemas.py`, `generator.py`, `storage.py`, `python -m player_model.profiles`), preserving `raw_statistics`, nulling unmeasured physical traits and dependent ratings, flagging `stamina_proxy`, and keeping `role_policy_defaults` separate (§7–§8, §18).

## 15. Player-Conditioned Utility AI & Profile-Aware Tactics (Step 15)

- `player_model/embeddings/conditioning.py`: maps each `PlayerProfile` (or missing profile fallback) into a normalized `[0, 1]` `PlayerConditioningVector` (`extract_conditioning_vector`), keeping explicit track of `sourced_fields` vs `defaulted_fields` filled solely inside the policy layer (§11.5).
- `agents/policies/utility.py`: implements `UtilityWeightsConfig` (explicit configurable scoring weights avoiding hard-coded magic constants), `ScoredActionCandidate`, role constraints (`GK` delegated to `SimpleGoalkeeperPolicy`, defensive vs attacking role priors), and `UtilityPolicy` evaluating in-possession (`Shoot`, candidate `Pass`, open-space `Dribble`, `Hold`, `Clear`) and off-ball (`Tackle` at close range `<= 2.2 m`, `Press`, `Intercept`, `Move`) decisions from player conditioning, observation, and `TeamInstruction` (§9, §11.2).
- `agents/player_agent.py` & `tactics/{roles,controller}.py`: provide `create_utility_agents` alongside `create_baseline_agents`, and optionally condition presser cost, support/cover radii, and anchors on loaded `PlayerProfile` cohorts while remaining backward compatible when `player_profiles=None`.

## 16. Behavioural Event Data & Leakage-Free Splits (Step 16)

- `player_model/behaviour/`: separates event-derived decision patterns from aggregate season statistics (§2.6, §7.4). `extractor.py` converts chronological event sequences into `ContextualBehaviourExample` records (pitch zone, goal distance/angle, running match scoreline, prior event context, pressure, pass direction/length bins, cross/progression markers, risk tier, and simulator-aligned `BehaviouralActionLabel` / `CoarseDecisionClass`) and aggregates per-player action/spatial distributions plus shrinkage-normalized empirical tendencies (`PlayerBehaviouralProfile`).
- `splits.py` & `storage.py`: enforce match-level, chronological temporal, and held-out-player disjoint splits (`assert_disjoint_splits`, rebuilding training fingerprints strictly from train examples per §2.8 & §7.7) and persist compressed `.json.gz` datasets, JSON summaries, and optional Parquet tables (`python -m player_model.behaviour --parquet --inspect <player_id>`).
- `player_model/embeddings/conditioning.py`: supports explicit `stats_only` vs `stats_plus_event_behaviour` (`include_behaviour` toggle + optional `PlayerBehaviouralProfile`) conditioning paths in `UtilityPolicy` and `create_utility_agents` for Experiment E5 ablations.

## 17. Behavioural Imitation Learning & Policies (Step 17)

- `training/imitation/`: trains a shared parameter-conditioned PyTorch MLP (`ActionImitationNet`) to estimate `P(a_t | o_t, z_i)` (`PASS`, `DRIBBLE`, `SHOOT`, `CLEAR`) together with pass-direction and risk heads (§11.3, §2.11). `features.py` shares a single 37-dim attacking-frame encoder between historical event examples (`encode_example_features`) and live match snapshots (`encode_observation_features`) for zero train-serving skew across both halves.
- `trainer.py` & `storage.py`: train deterministically on leakage-free match/temporal splits (looking up player conditioning strictly from `train` data), compute held-out accuracy, macro-F1, NLL, Brier score, 10-bin ECE, base-2 Jensen-Shannon divergence against empirical player distributions, and conditioning ablation `delta_NLL`, and save PyTorch `.pt` weights alongside §24.2 JSON metadata and §24.4 Markdown model cards (`python -m training.imitation`).
- `agents/policies/imitation.py` & `agents/player_agent.py`: implement `ImitationPolicy` (`ImitationPolicy.from_checkpoint`, direct imitation mode vs `prior_blend_weight` log-prior fusion over `UtilityPolicy`, deterministic & seeded stochastic modes, `GK` delegation to `SimpleGoalkeeperPolicy`) and `create_imitation_agents`, ensuring slot indices in `_build_agents` remain invariant to input player iteration order.

## 18. Behavioural Fidelity & Realism Evaluation (Step 18)

`training/evaluation/` validates §20 and §25 claims by executing controlled multi-seed simulations (`seeds >= 2`, never single matches) against held-out real-match behaviour:

- **Contracts (`schemas.py`)**: `PolicyVariant` (`rule_based`, `role_only_utility`, `stats_only_utility`, `full_utility`, `imitation`, `imitation_prior`), frozen pre-test `RealismThresholdConfig`, `FidelityEvaluationConfig`, Student-t `ConfidenceInterval`, per-match `MatchSimulationValidityReport`, `BehaviouralFidelityMetrics`, and `ComparativeFidelityReport`.
- **Statistical & Spatial Metrics (`metrics.py`)**: Base-2 `distribution_jsd`, support-smoothed `smoothed_kl_divergence`, 1D Wasserstein `earth_movers_distance_1d` (`x`, `abs(y - mid_y)`, shot distance), `pearson_correlation`, and 95% `compute_confidence_interval`.
- **Multi-Seed Simulation Runner (`runner.py`)**: `assign_reference_lineups` binds 22 simulation slots to unique-per-team real profiles by role/group; `run_variant_matches` runs deterministic headless matches with exported validity invariants (`has_illegal_possession`, `count_boundary_violations`) and `replay_recorded_match` checks while recording attacking-frame on-ball/off-ball decision accumulators.
- **Comparative Evaluator & CLI (`evaluator.py`, `__main__.py`)**: Computes aggregate, per-role, and per-player fidelity metrics + cross-player tendency correlations, checks frozen realism bounds, quantifies JSD improvement over `role_only_utility`, assigns §25 claim support levels, and writes reports via `python -m training.evaluation`.

## 19. Multi-Agent Simultaneous Environment, Rewards & RL Policy API (Step 19)

Step 19 wraps the authoritative `SimulationEngine` behind a deterministic simultaneous multi-agent API compatible with PettingZoo `ParallelEnv` and CTDE (§11.4, §11.5, §12, §18 Milestone 6):

- **Discrete Action Space & Policy Adapter (`agents/policies/rl_policy.py`)**: Defines 12 tactical meta-actions (`RLActionChoice`), builds strict legal action masks (`compute_rl_action_mask`) consistent with live `AgentObservation` / `TeamInstruction` / GK role constraints, safely decodes choices via `UtilityPolicy` candidates (`decode_rl_action`), and bridges queued or selector actions in `RLPolicy` (`create_rl_agents`).
- **Modular Section 12 Rewards & Safeguards (`training/rewards/`)**: Separates team goals and territorial progression, quality-gated progressive passes (`>= 8 m`), high-quality close shots, tackles/interceptions/turnovers, dt-scaled continuous positioning/pressing rates, and smoothed reference KL penalties (`compute_behaviour_kl_penalty`). Enforces strict once-per-`event_id` deduplication, exact decision-frequency invariance (`elapsed_seconds`), and itemized `RewardComponentBreakdown` logging.
- **CTDE Encoders, Environment Wrapper & Hardware Benchmark (`training/rollout/`)**: Encodes 59-dim `(o_i, z_i, c_i)` local observations (reusing canonical 37-dim imitation features) and 173-dim global CTDE critic state (`state()`); provides typed space specs (with optional `.to_gymnasium_space()`), `FootballMultiAgentEnv` (with optional `.to_pettingzoo_parallel_env()`), half-time transitions, scripted `RuleBased`/`Utility`/`Imitation` opponents, and `python -m training.rollout` hardware throughput/memory budgeting.

## 20. CTDE Multi-Agent PPO (MAPPO) & Decentralized Execution (Step 20)

Step 20 adds Centralized Training, Decentralized Execution (CTDE) reinforcement learning in `training/mappo/` and `training/configs/mappo_default.yaml` (§11.4, §18 Milestone 6, §20.4, §24):

- **Parameter-Shared Actor & Centralized Critic (`networks.py`, `schemas.py`)**: `MAPPOActorNet` outputs masked discrete logits over the 12 `RLActionChoice` tactical actions with configurable `ActorConditioningMode` (`shared_base`, `shared_role`, `shared_player`) supporting E7 conditioning ablations; `MAPPOCriticNet` takes concatenated CTDE inputs (`global_state` 173 + `agent_obs` 59 = 232 dims) so team-symmetric home and away value targets stay distinguishable.
- **Trajectory Buffer & PPO Loop (`buffer.py`, `trainer.py`)**: `MAPPOBuffer` computes terminal-aware GAE(`lambda`) without bootstrapping across `done=1.0` boundaries; `train_mappo` runs deterministic clipped PPO actor updates, MSE critic updates, entropy bonuses, gradient clipping, periodic checkpointing, and optional `time_budget_seconds` early stopping. `benchmark_mappo_rollout_and_update` profiles one rollout + PPO update cycle before long runs.
- **Checkpoints, Model Cards & Decentralized Execution (`storage.py`, `policy.py`, `__main__.py`)**: Persists `mappo_actor.pt`, `mappo_critic.pt`, full §24.2 `mappo_metadata.json`, and §24.4 `model_card.md`. Decentralized execution (`load_mappo_actor`, `create_mappo_agents`, `PolicyVariant.MAPPO` in `training/evaluation/`) requires only the actor network alongside local observations and `RLPolicy` masks.

## 21. Controlled Research Experiment Suite E1–E8 (Step 21)

Step 21 operationalizes §20.4 (`E1`–`E8`) and §24.4 experiment protocol in `training/experiments/`, [research_suite.yaml](experiments/configs/research_suite.yaml), and [experiment_protocol.md](docs/experiment_protocol.md):

- **Pre-Test Governance & Run Tracking (`schemas.py`, `tracker.py`)**: `ExperimentSuiteConfig` freezes `seeds >= 2`, horizon ticks, training budgets, and `RealismThresholdConfig` before evaluation; `log_experiment_run` persists reproducible JSON records under `experiments/results/runs/`.
- **Unified Multi-Seed E1–E8 Runner (`runner.py`)**: Shares one multi-seed comparison pass across `E1` (`role_only` vs conditioned identity), `E2` (`rule_based` vs `UtilityPolicy`), `E3` (`full_utility` vs CTDE `MAPPO`), and `E5` (`stats_only` vs stats+behaviour); executes controlled `use_tactical_controllers` ablation (`E4`), `fidelity_kl` vs `performance_goal` MAPPO reward balance trade-off (`E6`), `SHARED_BASE`/`SHARED_ROLE`/`SHARED_PLAYER` MAPPO conditioning comparisons (`E7`), and leakage-checked disjoint seen-vs-unseen player generalization (`E8` via `split_behaviour_by_players` + `assert_disjoint_splits`).
- **Markdown Synthesis & CLI (`report.py`, `__main__.py`)**: Saves complete structured `e1_to_e8_suite.json` results plus `experiments/reports/research_experiments_report.md` summarizing confidence intervals, validity checks, and §25 claim gating via `python -m training.experiments`.

## 22. Advanced Rules & Substitutions (Step 22)

Step 22 completes §5, §13.9 (#10–#12), §18 Milestone 7, and §19.3 in `simulation/rules/{offside,fouls,substitutions}.py`, `simulation/config.py`, `configs/simulation_default.yaml`, `simulation/world_state.py`, `simulation/player_state.py`, `simulation/events/schemas.py`, `simulation/engine.py`, `simulation/replay/player.py`, `simulation/actions/execution.py`, and penalty restart logic in `agents/policies/{rule_based,utility}.py`:

- **Offside (`simulation/rules/offside.py`, `PendingOffsideState`)**: `compute_offside_line_x` applies Law 11 (`max(halfway_x, ball_att_x, second_last_defender_x)`) in the attacking frame; `evaluate_pass_offside_candidates` records attackers past the offside line when open-play kicks occur (excluding `GOAL_KICK`, `THROW_IN`, `CORNER_KICK`, and `KICK_OFF`), and `check_offside` triggers an indirect `FREE_KICK` stoppage plus `OFFSIDE`/`FREE_KICK` events once an offside candidate touches/gains possession.
- **Fouls, Cards & Penalties (`simulation/rules/fouls.py`, `CardType`, `RulesConfig`)**: Evaluates late/from-behind/reckless tackles (`TackleAction` movement chase in `actions/execution.py`) and high-speed ball-carrier collisions with deterministic SHA-256 probability and severity rolls, issuing `YELLOW`, `SECOND_YELLOW_RED`, or direct `RED` (`PlayerAvailability.SENT_OFF`) alongside `FOUL`, `CARD`, and either `FREE_KICK` or `RestartType.PENALTY` (`PENALTY_KICK`) at the `11.0 m` defending penalty spot. Penalty takers within `12.5 m` of goal automatically strike at goal during `RESTART`.
- **Substitutions & Replay Parity (`simulation/rules/substitutions.py`, `bench_players`, `substituted_players`, `bench_agents`)**: Enforces `max_substitutions_per_team` (`5` default), stoppage/half-time eligibility, and substitution swaps (`can_substitute`, `apply_substitution`, `check_automatic_substitutions`) while archiving exited players (`PlayerAvailability.SUBSTITUTED`) so active `WorldState.players` never exceeds 22 (`11` per team). `SimulationEngine` registers `bench_agents` (or lazy `RuleBasedPolicy` fallbacks), and `create_replay_engine` mirrors bench agents for lossless replay verification.

## 23. FastAPI Backend & PySide6 Desktop Interface (Step 23)

Step 23 delivers §5, §17.1–§17.3, and §18 Milestone 8 cleanly decoupled from core `simulation/` physics across `backend/` and `visualization/desktop/`:

- **FastAPI Backend (`backend/`)**: `CatalogService` indexes generated `PlayerProfileCohort`s under `data/profiles/` with fallback exhibition clubs; `MatchSessionManager` provides thread-safe match preview/validation (rejecting duplicate players or missing/misplaced goalkeepers), engine creation with automatic reserve/bench agents, live stepping/pause/resume/stop/speed/tactics updates, statistics & event summaries, `MatchReplay` export, and monotonically sequenced (`match_id`, `tick`, `sequence_number`) snapshots; `ExperimentService` serves saved/queued experiment summaries. REST routes (`backend/api/routes/{catalog,matches,experiments}.py`) and `WS /ws/matches/{match_id}` (`backend/api/websocket/matches_ws.py`) expose all §17.1 endpoints via `create_app()` and `python -m backend.main`.
- **PySide6 Desktop Application (`visualization/desktop/`)**: `BackendBridge` communicates solely with FastAPI routes (either embedded in-process `TestClient` or live `--api-url` HTTP server) paired with `SequenceStreamTracker` for stale/duplicate filtering and gap-triggered `/snapshot` recovery. `PitchCanvasWidget` (`QPainter`) reuses `PitchTransform` and `interpolate_world_for_display` without mutating state. Modular `screens/` implement Screen 1 (`HomeScreen`), Screen 2 (`TeamSelectionScreen`), Screen 3 (`LineupBuilderScreen` with filters, duplicate validation, and player profile view), Screen 4 (`TacticalSetupScreen` with live formation preview), Screen 5 (`MatchViewerScreen` with controls, speed `0.25x`–`4.0x`, live stats, events, tactics overrides, and clickable player inspector), and Screen 6 (`MatchReportScreen` with per-player tables, key events, and interactive replay player), launched via `FootballDesktopWindow` / `python -m visualization.desktop`.

## 24. Analytics, Research Dashboard & Reproducibility Packaging (Steps 24–25)

- **Match Analytics (`analytics/`)**: Implements §15 over authoritative simulation events and snapshots — L2-regularized `LogisticXGModel` (`analytics/xg/`) calibrated against processed StatsBomb shots with physics-prior fallback and `xA` pass attribution, normalized pitch occupancy grids (`analytics/heatmaps/`), directed teammate passing networks (`analytics/passing_networks/`), explainable role-aware `[1, 10]` player ratings (`analytics/player_ratings/`), and `MatchAnalyticsReport` assembly (`analytics/reports/`).
- **Analytics API & Screen 7 Dashboard**: Exposes `GET /matches/{match_id}/analytics` (`backend/api/routes/analytics.py`) and `GET /experiments` (`backend/api/routes/experiments.py`). PySide6 integrates heatmaps, passing networks, shot maps, and role-aware ratings into Screen 6's Analytics tab and adds Screen 7 (`ResearchDashboardScreen`, `MetricBarChartWidget`) for E1–E8 comparison and §25 claim gating.
- **Packaging & Reproducibility (`pyproject.toml`, `scripts/verify_reproducibility.py`, `docs/`)**: Adds `analytics*`/`scripts*` package discovery, `[project.scripts]` CLI entrypoints (`football-match`, `football-api`, `football-desktop`, `football-verify`), full §24.4 docs (`player_profile_schema.md`, `action_space.md`, `reward_function.md`, `simulation_rules.md`, `api_reference.md`, `reproducibility.md`), and automated manifest/replay verification (`experiments/results/reproducibility_manifest.json`).

## 25. Dependency Direction

```text
simulation/coordinates.py
   ├── simulation/actions/schemas.py
   │      ├── simulation/player_state.py
   │      ├── simulation/ball_state.py
   │      └── simulation/config.py (also uses player_state)
   │             └── simulation/pitch.py
   ├── simulation/physics/{movement,ball,collisions,possession,goalkeeper}.py
   ├── simulation/world_state.py (uses ball_state, player_state, pitch)
   ├── simulation/events/schemas.py (uses world_state)
   ├── simulation/actions/{role_space,validation,execution}.py
   ├── simulation/rules/{goals,boundaries,periods,offside,fouls,substitutions}.py
   ├── simulation/engine.py (coordinates actions, physics, rules, agents, tactics)
   ├── simulation/replay/{schemas,period_transition,recorder,player}.py
   └── simulation/run_match.py (orchestrates full headless match runs and replay)

tactics/formations.py ──> simulation/*
tactics/roles.py ──> simulation/*, tactics/formations.py, player_model/{embeddings,profiles}/*
tactics/instructions.py ──> simulation/*, tactics/{formations,roles}.py
tactics/adaptation.py ──> simulation/*, tactics/instructions.py
tactics/controller.py ──> simulation/*, tactics/{roles,instructions,adaptation}.py, player_model/profiles/*
agents/{memory,observations,base,player_agent,policies/*}.py ──> simulation/*, tactics/*, player_model/{behaviour,embeddings,profiles}/*, training/imitation/*
agents/action_space.py ──> simulation/actions/role_space.py
analytics/{xg,heatmaps,passing_networks,player_ratings,reports}/* ──> simulation/*, player_model/ingestion/storage.py, numpy, scipy
visualization/replay/playback.py ──> simulation/*
visualization/pygame_viewer/{projection,hud,renderer,app}.py ──> simulation/*, tactics/*, visualization/replay/*
backend/{main,api/*,services/*}.py ──> simulation/*, tactics/*, agents/*, analytics/*, player_model/profiles/*, fastapi
visualization/desktop/{client,pitch_widget,analytics_canvas,main_window,screens/*}.py ──> backend/{main,api/schemas/*}, analytics/*, visualization/{pygame_viewer/{hud,projection},replay/playback}, simulation/*, tactics/*, PySide6
scripts/verify_reproducibility.py ──> simulation/*, training/experiments/schemas.py
player_model/ingestion/{schemas,provider,statsbomb,storage}.py ──> simulation/{coordinates,player_state}.py, player_model/validation/coverage.py
player_model/validation/coverage.py ──> simulation/player_state.py, player_model/ingestion/schemas.py
player_model/features/per90.py ──> player_model/ingestion/schemas.py, simulation/coordinates.py
player_model/normalization/percentiles.py ──> simulation/{coordinates,player_state}.py
player_model/profiles/{schemas,generator,storage}.py ──> player_model/{features,ingestion,normalization,validation}/*, simulation/*
player_model/behaviour/{schemas,extractor,splits,storage}.py ──> player_model/{ingestion,normalization,validation}/*, simulation/*
player_model/embeddings/conditioning.py ──> player_model/{behaviour,normalization,profiles}/*, simulation/{coordinates,player_state}.py
training/imitation/{schemas,features,model,trainer,storage}.py ──> agents/observations.py, player_model/*, simulation/*, torch
training/evaluation/{schemas,metrics,runner,evaluator}.py ──> agents/*, player_model/*, simulation/*, tactics/*, training/{imitation,mappo}/*, scipy
training/rewards/{schemas,calculator}.py ──> simulation/*, tactics/instructions.py, numpy
training/rollout/{schemas,encoding,env,benchmark}.py ──> agents/*, player_model/*, simulation/*, tactics/*, training/{imitation,rewards}/*
training/mappo/{schemas,networks,buffer,storage,trainer,policy}.py ──> agents/*, player_model/*, simulation/*, tactics/*, training/{imitation,rollout}/*, torch, pyyaml
training/experiments/{schemas,tracker,report,runner}.py ──> player_model/*, simulation/coordinates.py, training/{evaluation,imitation,mappo,rewards,rollout}/*, pyyaml
```
