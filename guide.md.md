# 22-Agent Football Simulation

## Complete Project Specification, Architecture, Implementation Instructions, and Research Plan

**Purpose:** This document is the implementation specification for a
research-oriented and playable 2D football simulation in which 22 player
agents represent real footballers, use season-specific statistics and
learned behavioural tendencies, and compete under two team-level
tactical controllers.

**Status:** Architecture and roadmap specification. It does not imply
that the simulator, datasets, models, or interface have already been
implemented.

------------------------------------------------------------------------

# 1. Executive Summary

Build a hierarchical multi-agent football simulation with:

-   22 player agents: 11 per team.
-   Two team-level tactical controllers: one per team.
-   One authoritative shared football simulation environment.
-   A player-data pipeline that transforms real season statistics into
    normalized player profiles.
-   A behavioural modelling pipeline that learns how real players make
    decisions from historical event data and, where available, tracking
    data.
-   A hybrid decision architecture combining utility-based
    decision-making, imitation learning, and multi-agent reinforcement
    learning.
-   A playable 2D match viewer and lineup builder.
-   A headless simulation mode for training, testing, and running large
    experiment batches.
-   A research and analytics layer for evaluating simulation validity,
    player behavioural fidelity, and team-level performance.

The system must separate **player identity**, **player
decision-making**, **team tactics**, **match physics**, **football
rules**, **visualization**, and **analytics**. These components must
communicate through documented interfaces rather than being tightly
coupled.

## 1.1 Core research question

> Can a hierarchical multi-agent learning system reproduce individual
> footballers' statistical and behavioural characteristics while
> collectively learning effective team-level football strategies in a
> physically simulated football environment?

## 1.2 Product objective

A user should be able to:

1.  Select two clubs, initially Liverpool and Manchester City.
2.  Select a season and competition.
3.  Build a starting XI for each team.
4.  Assign formations and player positions.
5.  Configure tactical instructions.
6.  Start a match.
7.  Watch a live 2D simulation.
8.  Inspect match events, player statistics, heatmaps, and analytics.
9.  Replay the match.
10. Compare simulations and experiments.

The initial system should support custom lineups and historical
player-season profiles when the required data is legally and technically
available.

## 1.3 Research objective

The system should support controlled experiments comparing:

-   Generic agents against player-conditioned agents.
-   Rule-based agents against utility-based agents.
-   Utility AI against imitation-learning policies.
-   Imitation learning against reinforcement learning.
-   Independent player decisions against team-controller coordination.
-   Statistics-only player profiles against statistics-plus-behaviour
    profiles.
-   Behavioural fidelity against match-winning objectives.

------------------------------------------------------------------------

# 2. Non-Negotiable Architectural Principles

1.  **The simulation engine is the source of truth.** Agents propose
    actions; the engine validates and executes them.
2.  **All agents observe a consistent world snapshot.** Do not let
    agents processed later in a loop see updates made by earlier agents
    in that same decision cycle.
3.  **The environment must be deterministic when supplied with the same
    seed, configuration, and action sequence.**
4.  **The simulation must run without the graphical interface.**
    Headless operation is required for training and batch experiments.
5.  **The frontend must never directly mutate simulation state.** It
    sends commands to the backend and renders authoritative state
    snapshots or events.
6.  **Player statistics and behavioural tendencies are separate
    concepts.** Season aggregates do not fully reveal decision-making
    patterns.
7.  **Keep raw data immutable.** Store source statistics and derived
    features separately, with transformation versions.
8.  **Do not train and evaluate on the same data.** Use temporal,
    match-level, or player-level splits as appropriate.
9.  **Do not use an LLM for every simulation tick.** Use deterministic
    physics and fast policies for moment-to-moment actions.
10. **Start with a credible simulation engine before advanced
    reinforcement learning.** RL will exploit defects in an unrealistic
    environment.
11. **Use one shared policy architecture initially, conditioned on
    player identity and role.** Do not begin by training 22 unrelated
    neural networks.
12. **Keep interfaces stable so decision policies can be replaced
    without rewriting the engine.**
13. **Distinguish realism from winning.** A team winning a match does
    not prove that the simulation is realistic.
14. **Record provenance and reproducibility information for every match
    and experiment.**
15. **Treat football rules as explicit engine modules.** Do not bury
    rule logic inside agent policies.

------------------------------------------------------------------------

# 3. High-Level System Architecture

The system contains the following major layers.

## 3.1 User interface

Responsibilities:

-   Club selection.
-   Season and competition selection.
-   Player search and selection.
-   Starting XI construction.
-   Formation selection.
-   Position assignment.
-   Tactical configuration.
-   Match start, pause, resume, speed control, and replay.
-   Live pitch visualization.
-   Match statistics and event timeline.
-   Player detail panels.
-   Experiment comparison.

Recommended technology: Python and PySide6.

## 3.2 Data acquisition and player modelling

Responsibilities:

-   Import team, player, season, competition, event, and tracking data.
-   Validate and normalize raw data.
-   Calculate per-90 statistics.
-   Calculate positional percentiles.
-   Handle small sample sizes.
-   Generate technical, physical, tactical, and behavioural profiles.
-   Generate player embeddings where appropriate.
-   Preserve data provenance and transformation versions.

Recommended technology: Python, Pandas or Polars, Pydantic, PostgreSQL,
and Parquet.

## 3.3 Team-level tactical controllers

There are two controllers, one for each team.

Responsibilities:

-   Select or maintain a formation.
-   Define team width and depth.
-   Set pressing intensity.
-   Set defensive line height.
-   Set build-up style.
-   Set transition behaviour.
-   Define role-specific instructions.
-   Adapt instructions to scoreline, match time, opponent shape,
    possession, and fatigue.

Controllers provide strategic instructions. They must not micromanage
every player movement.

## 3.4 Player agents

There are 22 player agents.

Responsibilities:

-   Observe local match information.
-   Receive team instructions.
-   Select actions.
-   Maintain individual memory and state.
-   Apply player-specific tendencies.
-   Execute a policy conditioned on player profile and role.
-   Report action and decision metadata for analysis.

All agents should implement the same interface.

## 3.5 Shared simulation engine

Responsibilities:

-   Maintain authoritative world state.
-   Update player coordinates and velocities.
-   Update ball position, velocity, and height.
-   Resolve movement and collisions.
-   Resolve possession.
-   Execute passes, shots, tackles, and other actions.
-   Enforce pitch boundaries and match rules.
-   Maintain match clock and period state.
-   Emit match events.
-   Record state transitions.

Recommended technology: custom Python engine using NumPy initially.

## 3.6 Training and research

Responsibilities:

-   Imitation learning.
-   Multi-agent reinforcement learning.
-   Policy evaluation.
-   Reward experimentation.
-   Behavioural fidelity evaluation.
-   Batch match simulation.
-   Experiment tracking and reproducibility.

Recommended technology: PyTorch, Gymnasium, PettingZoo, MLflow, and a
MAPPO implementation in PyTorch or a suitable multi-agent framework.

## 3.7 Analytics and visualization

Responsibilities:

-   Live 2D rendering.
-   Match replay.
-   Player heatmaps.
-   Passing networks.
-   Shot maps.
-   xG and xA summaries where data and models support them.
-   Possession and passing metrics.
-   Agent decision logs.
-   Experiment dashboards.

------------------------------------------------------------------------

# 4. Recommended Technical Stack

Use the following stack as the initial default. Revisit choices only
when a measured requirement justifies a change.

  -----------------------------------------------------------------------
  Area                    Recommended technology  Purpose
  ----------------------- ----------------------- -----------------------
  Main backend            Python 3.12+            Simulation, modelling,
                                                  training

  Numerical computation   NumPy                   Vectorized state and
                                                  physics calculations

  Data processing         Pandas or Polars        Data ingestion and
                                                  feature engineering

  Validation              Pydantic                Typed data contracts

  ML framework            PyTorch                 Neural policies and
                                                  models

  Environment interface   Gymnasium               Environment API where
                                                  suitable

  Multi-agent interface   PettingZoo              Multi-agent environment
                                                  API

  RL baseline             Stable-Baselines3       Suitable single-agent
                                                  baselines

  Multi-agent RL          MAPPO implementation in Centralized training
                          PyTorch or compatible   and decentralized
                          framework               execution

  Initial visualization   Pygame                  Rapid 2D pitch
                                                  prototype

  Desktop frontend        PySide6                 User-facing application

  Backend API             FastAPI                 HTTP and WebSocket
                                                  interface

  Persistent database     PostgreSQL              Teams, players,
                                                  seasons, matches,
                                                  experiments

  Bulk training data      Parquet                 Event, state, and
                                                  trajectory storage

  Experiment tracking     MLflow                  Configurations,
                                                  metrics, model versions

  Testing                 Pytest                  Unit and integration
                                                  tests

  Packaging               pyproject.toml          Dependencies and
                                                  project configuration

  Version control         Git                     Source and experiment
                                                  configuration tracking
  -----------------------------------------------------------------------

## 4.1 Important library distinctions

-   Gymnasium is primarily a single-agent environment API.
-   PettingZoo supports multi-agent environment interfaces, including
    simultaneous-action environments.
-   Stable-Baselines3 is primarily a single-agent RL library. It is
    useful for baselines, but it is not by itself a complete MAPPO
    solution.
-   MAPPO can be implemented in PyTorch or through an appropriate
    multi-agent framework.
-   Pygame is suitable for the initial prototype. A PySide6 desktop
    interface can be introduced later.
-   Do not add distributed infrastructure, Kubernetes, or microservices
    before the core engine and data contracts are stable.

## 4.2 Initial development environment

Use:

-   Python virtual environment or a reproducible environment manager.
-   Git repository.
-   `pyproject.toml` for dependencies and tooling.
-   `.env` for local secrets and configuration.
-   A configuration directory for simulation parameters.
-   A separate data directory for raw, processed, and generated
    datasets.

Never commit API keys, credentials, private data, or licensed datasets
to source control.

------------------------------------------------------------------------

# 5. Repository Structure

Use a modular monorepo initially.

``` text
football-multi-agent-simulation/
│
├── backend/
│   ├── api/
│   │   ├── routes/
│   │   ├── websocket/
│   │   └── schemas/
│   └── main.py
│
├── simulation/
│   ├── engine.py
│   ├── world_state.py
│   ├── pitch.py
│   ├── physics/
│   │   ├── movement.py
│   │   ├── ball.py
│   │   ├── collisions.py
│   │   └── possession.py
│   ├── rules/
│   │   ├── boundaries.py
│   │   ├── goals.py
│   │   ├── offside.py
│   │   ├── fouls.py
│   │   └── periods.py
│   ├── actions/
│   ├── events/
│   ├── replay/
│   └── run_match.py
│
├── agents/
│   ├── base.py
│   ├── player_agent.py
│   ├── observations.py
│   ├── memory.py
│   ├── policies/
│   │   ├── rule_based.py
│   │   ├── utility.py
│   │   ├── imitation.py
│   │   └── rl_policy.py
│   └── action_space.py
│
├── tactics/
│   ├── controller.py
│   ├── formations.py
│   ├── roles.py
│   ├── instructions.py
│   └── adaptation.py
│
├── player_model/
│   ├── ingestion/
│   ├── validation/
│   ├── features/
│   ├── normalization/
│   ├── profiles/
│   ├── embeddings/
│   └── behaviour/
│
├── training/
│   ├── imitation/
│   ├── mappo/
│   ├── rewards/
│   ├── rollout/
│   ├── evaluation/
│   └── configs/
│
├── analytics/
│   ├── xg/
│   ├── heatmaps/
│   ├── passing_networks/
│   ├── player_ratings/
│   └── reports/
│
├── visualization/
│   ├── pygame_viewer/
│   └── replay/
│
├── frontend/
│   ├── src/
│   ├── components/
│   ├── pages/
│   └── services/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── profiles/
│   ├── trajectories/
│   └── README.md
│
├── experiments/
│   ├── configs/
│   ├── results/
│   └── reports/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── simulation/
│   └── regression/
│
├── configs/
├── docs/
├── scripts/
├── pyproject.toml
├── README.md
└── .gitignore
```

Keep the simulation engine independent of FastAPI, PySide6, and the
graphical renderer. The same engine must support headless training and
interactive playback.

------------------------------------------------------------------------

# 6. Football Data Acquisition

## 6.1 Data categories

Collect data in separate categories.

### A. Entity and identity data

-   Player ID.
-   Player name.
-   Team ID.
-   Competition.
-   Season.
-   Primary position.
-   Secondary positions.
-   Preferred foot, if reliably sourced.
-   Height and other physical metadata only where permitted and
    relevant.

### B. Season-level performance data

Potential fields:

-   Minutes played.
-   Starts and appearances.
-   Goals.
-   Assists.
-   Shots.
-   Shots on target.
-   xG.
-   xA.
-   Passes attempted and completed.
-   Progressive passes.
-   Key passes.
-   Crosses.
-   Dribbles attempted and completed.
-   Tackles.
-   Interceptions.
-   Pressures.
-   Aerial duels.
-   Defensive actions.
-   Fouls and cards.

Availability differs by provider and competition.

### C. Event-level data

Where available:

-   Event timestamp.
-   Match ID.
-   Player ID.
-   Team ID.
-   Event type.
-   Start coordinates.
-   End coordinates.
-   Outcome.
-   Pressure context.
-   Body part.
-   Pass type.
-   Shot outcome.
-   Related event IDs.

### D. Tracking data

Where licensed and available:

-   Player coordinates over time.
-   Player velocities.
-   Ball coordinates.
-   Ball height.
-   Frame timestamps.
-   Tracking confidence.

Tracking data is especially valuable for learning off-ball movement,
spacing, pressing, and defensive shape. Event data alone usually does
not provide complete off-ball behaviour.

## 6.2 Potential data sources

Investigate the following sources. Do not assume that every source
provides a free API or unrestricted access.

-   StatsBomb Open Data: https://github.com/statsbomb/open-data
-   StatsBomb: https://www.statsbomb.com/
-   football-data.org: https://www.football-data.org/
-   FBref: https://fbref.com/
-   Understat: https://understat.com/

Before selecting a source, verify:

1.  Competition and season coverage.
2.  Player and event coverage.
3.  Whether tracking data is available.
4.  API or download limitations.
5.  Attribution requirements.
6.  License and permitted use.
7.  Whether commercial use or redistribution is prohibited.
8.  Whether automated access is allowed.

Start with one legally usable historical dataset. Do not make the entire
architecture depend on one provider.

Before ingestion, verify coverage for two complete starting XIs, including
keepers and required fields. If coverage fails, try another permitted
season or competition. Label synthetic fixtures as test-only. They
cannot satisfy MVP acceptance.

## 6.3 Data provenance

Every imported dataset must record:

-   Provider.
-   Source URL or dataset identifier.
-   Retrieval date.
-   Competition.
-   Season.
-   Data version.
-   License or terms reference.
-   Transformation version.
-   Known coverage limitations.

Raw files must be immutable. Store transformed data separately.

------------------------------------------------------------------------

# 7. Player Profile Generation

Each selected player-season should produce a structured profile.

The profile has four distinct sections.

## 7.1 Technical attributes

Examples:

-   Passing.
-   First touch.
-   Dribbling.
-   Finishing.
-   Crossing.
-   Long shots.
-   Tackling.
-   Interception.
-   Heading.
-   Ball control.

## 7.2 Physical attributes

Examples:

-   Pace.
-   Acceleration.
-   Stamina.
-   Strength.
-   Agility.
-   Jumping.

Be careful: season-level event data does not directly reveal true
maximum speed, acceleration, or physical strength. Do not pretend these
attributes are directly measured when they are inferred or estimated.

## 7.3 Tactical attributes

Examples:

-   Positioning.
-   Off-ball movement.
-   Defensive awareness.
-   Pressing tendency.
-   Spatial awareness.
-   Support movement.
-   Transition behaviour.
-   Role suitability.

## 7.4 Behavioural fingerprint

Examples:

-   Forward-pass tendency.
-   Safe-pass tendency.
-   Dribble frequency.
-   Shooting tendency.
-   Risk preference.
-   Preferred attacking zones.
-   Crossing tendency.
-   Defensive aggression.
-   Ball retention tendency.
-   Movement preferences.

Behavioural fingerprints should be estimated from contextual event or
tracking data where possible. Aggregate season statistics can provide
priors but cannot fully identify the decisions a player makes in each
situation.

## 7.5 Feature engineering

Use:

-   Per-90 metrics.
-   Position-specific percentiles.
-   Competition-aware normalization.
-   Role-aware normalization.
-   Sample-size confidence.
-   Temporal weighting where appropriate.
-   Missing-value indicators.

Do not compare a centre-back's raw progressive pass count directly with
a winger's and assume the same interpretation.

## 7.6 Sample-size handling

A player with 150 minutes should not receive the same confidence as a
player with 2,500 minutes.

Use a sample-size adjustment or shrinkage approach. Record the number of
minutes and confidence for every derived feature.

For each attribute, version the inputs, units and mapping. Adjust for
opportunity and difficulty where available, then compute a role and
competition percentile p in [0,1] on training data. Use 0.5 + n/(n+k) × (p−0.5)
as a baseline, with sample size n and positive smoothing constant k
in matching units. Calibrate k on validation data and test outcomes
on held-out matches. Label proxies and record missing context.

## 7.7 Avoid target leakage

If a player profile is generated from a season's full statistics, do not
evaluate that profile against those same statistics and claim
independent reproduction.

Use:

-   Match-level train/validation/test splits.
-   Temporal splits.
-   Separate seasons where appropriate.
-   Held-out matches.
-   Held-out players for generalization experiments where appropriate.

------------------------------------------------------------------------

# 8. Player Profile Schema

Maintain both raw data and normalized/derived data.

Example schema:

``` json
{
  "player_id": "player_001",
  "team_id": "team_001",
  "season": "2025-26",
  "competition": "competition_id",
  "position": "RW",
  "minutes_played": 2400,
  "raw_statistics": {
    "goals": null,
    "assists": null,
    "xg": null,
    "xa": null,
    "progressive_passes": null,
    "successful_dribbles": null
  },
  "attributes": {
    "pace": 0.92,
    "dribbling": 0.91,
    "passing": 0.84,
    "finishing": 0.94,
    "stamina": 0.87
  },
  "behaviour": {
    "dribble_tendency": 0.85,
    "forward_pass_tendency": 0.78,
    "shooting_tendency": 0.72,
    "risk_preference": 0.80
  },
  "data_quality": {
    "sample_confidence": 0.91,
    "missing_fields": [],
    "source_ids": []
  },
  "profile_version": "1.0"
}
```

The ratings are illustrative. Declare required fields before import.
Reject profiles missing required data. Keep unavailable optional values
null, flag them and omit dependent ratings. Record any role defaults
used by policies separately from sourced values.

Store:

-   Raw statistics.
-   Derived attributes.
-   Behavioural features.
-   Data quality.
-   Source references.
-   Transformation version.
-   Profile version.

Do not store only the final 0--1 ratings.

------------------------------------------------------------------------

# 9. Agent Architecture

## 9.1 Common player-agent interface

All 22 agents must implement a common interface.

``` python
class PlayerAgent:
    def __init__(self, profile, policy, role):
        self.profile = profile
        self.policy = policy
        self.role = role
        self.memory = {}

    def observe(self, world_state):
        """Return the agent's observation from a world snapshot."""
        raise NotImplementedError

    def decide(self, observation, team_instruction):
        """Return a proposed action."""
        raise NotImplementedError

    def update_memory(self, observation, action, result):
        """Update internal memory after action resolution."""
        raise NotImplementedError
```

The exact interfaces should use typed data structures rather than
unvalidated dictionaries in production code.

## 9.2 Agent identity

Each agent receives:

-   Player ID.
-   Player-season profile.
-   Position.
-   Tactical role.
-   Preferred foot if available.
-   Technical attributes.
-   Physical attributes.
-   Tactical attributes.
-   Behavioural fingerprint.
-   Policy version.
-   Memory state.

## 9.3 Agent observation

A player's observation may include:

-   Own coordinates and velocity.
-   Ball coordinates, velocity, and height.
-   Possession status.
-   Teammate positions.
-   Opponent positions.
-   Goal coordinates.
-   Distance and angle to goal.
-   Nearby defenders.
-   Passing lanes.
-   Interception risk estimates.
-   Stamina.
-   Match clock.
-   Scoreline.
-   Current role.
-   Team instructions.
-   Recent relevant events.

The observation design must avoid giving an agent information that it
would not realistically have, unless the experiment explicitly tests
full-information agents.

Filter the shared snapshot by configured sight range and facing angle.
Outside the cone, retain only timestamped last sightings until expiry.
Apply the same filter to derived features such as interception risk.
Test that moving an unseen opponent cannot change a local observation.

## 9.4 Agent action space

Start with a manageable action space.

  Action              Parameters
  ------------------- -----------------------------------------
  Move                Direction, intensity
  Pass                Target, pass type, power
  Shoot               Direction, power, shot type
  Dribble             Direction, intensity
  Tackle              Target, timing
  Intercept           Target position
  Press               Opponent target
  Hold                Maintain possession
  Clear               Direction and power
  Goalkeeper action   Positioning, catch, parry, distribution

The action space should be role-aware. Goalkeepers, centre-backs,
midfielders, and forwards do not need identical action distributions.

Define preparation, execution and recovery in ticks per action. Allow
voluntary cancellation only during preparation. Recheck eligibility at
execution, apply each kick once and block incompatible actions through
recovery. A stoppage clears pending actions.

## 9.5 Agent memory

Memory can include:

-   Recent actions.
-   Current tactical assignment.
-   Recent opponent tendencies observed in the match.
-   Last known marking assignment.
-   Fatigue.
-   Recent failed or successful actions.
-   Short-term context needed to avoid oscillating decisions.

Do not use unbounded textual memory. Keep state structured and bounded.

------------------------------------------------------------------------

# 10. Team-Level Tactical Controllers

There are two controllers, one per team.

## 10.1 Controller responsibilities

-   Formation.
-   Defensive line height.
-   Pressing intensity.
-   Team width.
-   Team depth.
-   Build-up strategy.
-   Attacking transition.
-   Defensive transition.
-   Compactness.
-   Marking strategy.
-   Role instructions.
-   Match-state adaptation.

## 10.2 Example tactical instruction

``` python
team_instruction = {
    "formation": "4-3-3",
    "defensive_line": 0.80,
    "pressing_intensity": 0.85,
    "build_up": "direct",
    "attacking_width": 0.75,
    "transition": "counter_press",
    "defensive_compactness": 0.70
}
```

Values are normalized example parameters, not a claim about a real
club's tactics.

## 10.3 Controller adaptation

Controllers may adapt based on:

-   Current score.
-   Match time.
-   Opponent formation.
-   Opponent pressing.
-   Ball location.
-   Possession state.
-   Player stamina.
-   Tactical effectiveness.
-   Red cards or substitutions if implemented.

## 10.4 Division of responsibility

The controller sets team-level strategy and role constraints.

The player agent decides how to act locally.

For example:

-   Controller: maintain width and press high.
-   Winger agent: choose whether to press a fullback, block a passing
    lane, or recover position.
-   Midfielder agent: choose whether to support the press or protect
    central space.

The controller must not dictate every coordinate update.

Assign off-ball players formation anchors relative to the ball and
phase of play. Select the nearest eligible presser by arrival time.
Others cover lanes or offer support while maintaining minimum spacing.
Use distinct entry and exit thresholds and a minimum hold time for
tactical changes. Test that small fluctuations cannot cause switching.

------------------------------------------------------------------------

# 11. Decision-Making Architecture

Use a staged hybrid approach.

## 11.1 Stage 1: Rule-based baseline

Build simple, deterministic policies for:

-   Formation positioning.
-   Ball pursuit.
-   Basic passing.
-   Basic shooting.
-   Defensive pressure.
-   Goalkeeper behaviour.

Purpose: verify that the engine works.

## 11.2 Stage 2: Utility AI

Use utility scoring for fast, interpretable decisions.

For a player holding the ball, possible actions include:

-   Pass.
-   Dribble.
-   Shoot.
-   Hold.
-   Clear.

A utility model can evaluate:

-   Chance quality.
-   Defender proximity.
-   Passing-lane openness.
-   Teammate position.
-   Player attributes.
-   Risk preference.
-   Team instruction.
-   Scoreline and match context.

Illustrative scoring:

``` python
utility = (
    w1 * chance_quality
    + w2 * passing_option_quality
    + w3 * player_skill_match
    - w4 * interception_risk
    - w5 * possession_loss_risk
)
```

Weights must be calibrated and tested. Do not hard-code illustrative
weights as if they were empirically established.

## 11.3 Stage 3: Behavioural imitation

Train models to estimate:

\[ P(a_t `\mid `{=tex}o_t, z_i) \]

Where:

-   (a_t) is the action.
-   (o_t) is the contextual observation.
-   (z_i) is the player-specific profile or embedding.

Potential prediction targets:

-   Pass versus dribble versus shoot.
-   Pass target or pass direction.
-   Shot selection.
-   Defensive action.
-   Movement or positioning.
-   Risk level.

Use event data for on-ball action patterns. Use tracking data for
off-ball movement when available.

## 11.4 Stage 4: Multi-agent reinforcement learning

Use MAPPO as the primary research candidate.

The recommended paradigm is Centralized Training, Decentralized
Execution (CTDE).

During training:

-   A centralized critic can observe global match state.
-   Actors learn from local observations, player profiles, and team
    instructions.
-   Training can use shared parameters conditioned on role and player
    embedding.

During execution:

-   Each player actor uses its own observation and team instruction.
-   The centralized critic is not required.
-   The environment remains authoritative.

Start with parameter-shared actors rather than 22 separate policies.

Compare:

-   One shared actor.
-   Shared actor with role embeddings.
-   Shared actor with player embeddings.
-   Separate team policies.
-   Specialized policies for selected roles.

## 11.5 Player-conditioned policy

Use the player profile as a conditioning input:

\[ a_i = `\pi`{=tex}\_`\theta`{=tex}(o_i,z_i,c_i) \]

Where:

-   (o_i): local observation.
-   (z_i): statistical and behavioural player embedding.
-   (c_i): team tactical instruction.
-   (a_i): selected action.

This allows a common policy architecture to produce different behaviours
for different players.

## 11.6 LLM usage

LLMs are optional and should be restricted to high-level functions such
as:

-   Explaining tactical changes.
-   Summarizing match events.
-   Generating natural-language match reports.
-   Translating user instructions into structured tactical
    configurations, subject to validation.

Do not use LLMs to calculate continuous player movement or update ball
physics every simulation frame.

------------------------------------------------------------------------

# 12. Reinforcement Learning Reward Design

Reward design must balance team success, individual role performance,
and player identity.

## 12.1 Team reward

Possible components:

-   Goals scored.
-   Goals conceded.
-   Change in possession value.
-   Chance creation.
-   Defensive success.
-   Tactical objective completion.

## 12.2 Individual reward

Possible components:

-   Successful action appropriate to role.
-   Good pass selection.
-   Successful tackle.
-   Interception.
-   Shot quality.
-   Support positioning.
-   Pressing contribution.

## 12.3 Behavioural reward

A possible regularization term is:

\[ R\_{`\text{behaviour}`{=tex}} =
-`\lambda `{=tex}D\_{`\mathrm{KL}`{=tex}}(
`\pi`{=tex}*{`\text{agent}`{=tex}}`\parallel`{=tex}`\pi`{=tex}*{`\text{reference}`{=tex}}
) \]

This penalizes divergence from a learned reference action distribution.

It must be applied carefully. An inaccurate reference distribution can
constrain the agent into unrealistic or ineffective behaviour.

## 12.4 Example initial reward table

  Component                       Illustrative value
  ----------------------------- --------------------
  Team goal                                      +10
  Team conceding                                 -10
  Successful progressive pass                   +0.5
  Successful tackle                             +0.5
  High-quality chance created                   +1.5
  Unnecessary possession loss                   -0.5
  Good role positioning                         +0.2
  Unnecessary risky action                      -0.3

These are placeholders for experiments, not recommended final values.

## 12.5 Reward design safeguards

-   Avoid rewarding raw pass count without considering pass quality.
-   Avoid rewarding shot volume without considering shot quality.
-   Avoid rewarding possession alone.
-   Avoid making every agent chase the ball.
-   Avoid rewarding a player for actions that are inappropriate to their
    role.
-   Avoid double-counting the same team event across many agents without
    considering scale.
-   Monitor reward hacking.

-   Pay event rewards once per event ID. Multiply continuous reward
    rates by elapsed simulation seconds. Log totals by component and
    verify that changing decision frequency preserves reward for the
    same timed trajectory.
-   Compare reward components independently.
-   Use ablation studies to understand which reward terms matter.

The research should explicitly examine the trade-off between behavioural
fidelity and match-winning performance.

------------------------------------------------------------------------

# 13. Simulation Engine Design

The engine is the authoritative source of match state.

## 13.1 Pitch

Use a nominal 105 m × 68 m pitch.

Coordinate system:

\[ x `\in [0,105]`{=tex}, `\qquad `{=tex}y `\in [0,68]`{=tex}\]

Document the orientation and ensure all systems use the same coordinate
convention.

## 13.2 Player state

Example:

``` python
PlayerState(
    x=52.0,
    y=34.0,
    vx=0.0,
    vy=0.0,
    stamina=100.0,
    has_ball=False
)
```

Production state should also include:

-   Player ID.
-   Team ID.
-   Role.
-   Facing direction.
-   Acceleration or movement constraints.
-   Current action state.
-   Injury or availability state if implemented.
-   Goalkeeper-specific state where relevant.

## 13.3 Ball state

Example:

``` python
BallState(
    x=52.0,
    y=34.0,
    vx=0.0,
    vy=0.0,
    height=0.0
)
```

Production ball state should include:

-   Velocity in all relevant dimensions.
-   Height and vertical velocity.
-   Spin if modelled.
-   Possession or last-touch information.
-   Current action origin.
-   Last player to touch the ball.

## 13.4 Simulation frequency

Start with 20 simulation updates per second.

At 20 Hz, run player decisions every 4 ticks and tactical reviews every
20 ticks by default. Version these intervals and reaction delays. Between
decisions continue movement or the current action without repeating kicks.
Process collisions, interruptions and rules every physics tick.

Use a fixed timestep. Do not make physics behaviour depend on rendering
frame rate.

The simulation clock and displayed match clock are separate concepts.
Define how simulation seconds map to football match minutes and how
stoppage time is represented.

## 13.5 Simultaneous action collection

All agents must observe the same world snapshot.

Correct sequence:

1.  Create an immutable observation snapshot.
2.  Generate observations for all active agents.
3.  Ask both tactical controllers for instructions.
4.  Collect proposed actions from all agents.
5.  Validate actions.
6.  Resolve conflicts and simultaneous interactions.
7.  Update player movement.
8.  Update ball physics.
9.  Resolve collisions and possession.
10. Enforce match rules.
11. Update stamina and match clock.
12. Emit events and save state.

Do not mutate the world while still collecting actions.

Resolve competing contacts in ascending time of impact within the tick.
Recheck eligibility after each contact and recompute affected trajectories.
Break exact ties by shortest reach distance, then a seeded draw over
sorted player IDs. Reversing agent iteration must preserve the result.

## 13.6 Simulation loop pseudocode

``` python
while match.is_running:

    snapshot = environment.create_snapshot()

    instructions = {
        team.id: team.controller.review_if_due(snapshot)
        for team in teams
    }

    proposed_actions = {}

    for player in active_players:
        observation = player.observe(snapshot)

        proposed_actions[player.id] = schedule_or_continue(
            player,
            observation,
            instructions[player.team_id]
        )

    resolved_actions = environment.validate_actions(
        proposed_actions,
        snapshot
    )

    environment.resolve_actions(resolved_actions)
    environment.update_player_movement()
    environment.update_ball_physics()
    environment.resolve_collisions()
    environment.resolve_possession()
    environment.check_rules()
    environment.update_stamina()
    environment.update_match_clock()
    environment.emit_events()
```

Between scheduled reviews reuse the last instructions. Call decide only
when due and eligible under section 9.4. Advance ongoing actions each tick.

## 13.7 Physics modules

Implement separately:

-   Player acceleration and velocity.
-   Maximum movement speed.
-   Turning and deceleration.
-   Ball velocity.
-   Ball friction and drag.
-   Ground passes.
-   Lofted passes.
-   Shots.
-   Ball height.
-   Ball-ground interaction.
-   Player-ball interaction.
-   Player-player collisions.
-   Possession control.
-   Goalkeeper interactions.

Use metres and seconds. Limit heading change to turn rate × dt and
velocity change to acceleration or braking limit × dt. Cap speed before
advancing position by velocity × dt. Reduce rolling speed by friction
deceleration × dt down to zero. Apply gravity in flight and a configured
bounce coefficient in [0,1] on landing.

Use swept contacts with configured radii and reach heights. Separate
overlaps and remove inward relative normal velocity for player collisions.
Check the whole ball crossing the line between ticks, inside the posts
and below the bar, before any boundary reset. Test fast shots and grazes.

## 13.8 Action resolution

Agents propose actions, but the engine must check:

-   Whether the player can perform the action.
-   Whether the player has possession when required.
-   Whether the target is valid.
-   Whether the action is physically possible.
-   Whether the action conflicts with another simultaneous action.
-   Whether the action is legal under the current match state.

Reject invalid actions with a logged reason. Continue any valid committed
action, otherwise coast under braking without initiating a ball action.

Keep one authoritative ball state. Only Controlled has an owner.
Derive player possession flags from it and keep last touch separately.
A kick enters In flight, loss of control enters Free, overlapping claims
enter Contested and stoppages enter Dead. For a live ball, resolve
eligible contacts under §13.5. Award control only within reach and
below the first-touch speed limit, otherwise deflect and leave it Free.

## 13.9 Football rules

Implement progressively:

1.  Pitch boundaries.
2.  Goal detection.
3.  Kick-off and restart state.
4.  Throw-ins.
5.  Goal kicks.
6.  Corner kicks.
7.  Fouls.
8.  Cards.
9.  Offside.
10. Periods and stoppage time.
11. Penalties.
12. Substitutions.

Do not claim complete football-rule coverage until each rule is
implemented and tested.

Use Kick-off → Live → Stoppage → Restart → Live. Goals restart with
the conceding team. Use crossing location and last touch for other exits.
Record restart team, spot and taker. While stopped, accept only setup
and the designated restart. Resume on a valid kick. Period end overrides
pending restarts and full time is terminal. Test one event per stoppage.

------------------------------------------------------------------------

# 14. Goalkeeper Modelling

Goalkeepers should be treated as specialized agents rather than ordinary
outfield players.

Their profile and action space should include:

-   Positioning.
-   Reaction.
-   Diving.
-   Catching.
-   Parrying.
-   Distribution.
-   One-on-one decisions.
-   Cross claiming.
-   Sweeper-keeper behaviour.

Goalkeeper observations should emphasize:

-   Ball trajectory.
-   Shot direction and velocity.
-   Shooter position.
-   Defender positions.
-   Goal geometry.
-   Rebound danger.
-   Crossing trajectories.

Implement a basic goalkeeper policy in the MVP. Advanced goalkeeper
learning can follow once the shooting and ball models are credible.

------------------------------------------------------------------------

# 15. Match Analytics

The analytics system must use events and states generated by the
simulation engine.

Potential outputs:

-   Final score.
-   Possession.
-   Pass completion.
-   Progressive passes.
-   Shots.
-   Shots on target.
-   xG.
-   xA where supported.
-   Tackles.
-   Interceptions.
-   Dribbles.
-   Player ratings.
-   Heatmaps.
-   Passing networks.
-   Shot maps.
-   Pressing and defensive metrics.
-   Match timeline.
-   Player decision histories.

## 15.1 xG

Build or integrate an xG model using appropriate shot features, such as:

-   Distance.
-   Angle.
-   Shot type.
-   Body part.
-   Defensive pressure.
-   Assist type.
-   Goalkeeper position, if available and reliably modelled.

Do not simply label every shot as xG based on a hand-written arbitrary
score. Document the model and calibration.

## 15.2 Player ratings

Player ratings should be role-aware and explainable.

Do not calculate ratings from goals and assists alone.

Include:

-   Offensive contribution.
-   Defensive contribution.
-   Possession contribution.
-   Role execution.
-   Decision quality.
-   Data confidence.

## 15.3 Decision logs

For research, store:

-   Observation or a reproducible observation reference.
-   Player profile version.
-   Policy version.
-   Team instruction.
-   Candidate actions where available.
-   Selected action.
-   Action parameters.
-   Action outcome.
-   Timestamp.
-   Match state.

Avoid storing unnecessary sensitive or proprietary data.

------------------------------------------------------------------------

# 16. Database Design

Use PostgreSQL for structured entities and Parquet for large event and
trajectory datasets.

Recommended logical tables:

  Table              Purpose
  ------------------ ------------------------------------
  Teams              Club identity
  Players            Player identity
  Competitions       Competition metadata
  Seasons            Season metadata
  PlayerSeasons      Player-team-season relationship
  PlayerStats        Raw season statistics
  PlayerProfiles     Derived attributes
  PlayerEmbeddings   Behavioural representations
  Matches            Match configuration and result
  Lineups            Starting XI and substitutions
  MatchEvents        Passes, shots, tackles, goals
  AgentDecisions     Observations and chosen actions
  MatchSnapshots     Optional periodic state snapshots
  Experiments        Research experiment metadata
  ModelVersions      Policy and model provenance
  TrainingRuns       Training configuration and metrics

Large per-frame state histories should not automatically be stored as
individual relational rows. Use compressed files or Parquet partitions
for trajectories.

## 16.1 Reproducibility metadata

Every match record should include:

-   Random seed.
-   Engine version.
-   Physics configuration version.
-   Rule configuration version.
-   Home and away lineups.
-   Player profile versions.
-   Policy versions.
-   Tactical controller versions.
-   Simulation timestep.
-   Match configuration.
-   Dataset provenance.

Derive independent random streams from the match seed and stable
component and agent IDs. Pin runtime versions and use canonical ID
ordering. Save the initial state, tick-indexed actions and external
commands, plus periodic state hashes. Replay recorded inputs through
the same engine and verify hashes and event order. Report the first
divergent tick. For autonomous matches also rerun from seed alone.

------------------------------------------------------------------------

# 17. API and Frontend Design

## 17.1 Backend API

Use FastAPI.

Suggested endpoints:

``` text
GET    /teams
GET    /teams/{team_id}/players
GET    /players/{player_id}
GET    /players/{player_id}/seasons
GET    /competitions
GET    /seasons

POST   /matches/preview
POST   /matches
GET    /matches/{match_id}
POST   /matches/{match_id}/pause
POST   /matches/{match_id}/resume
POST   /matches/{match_id}/stop
GET    /matches/{match_id}/events
GET    /matches/{match_id}/statistics
GET    /matches/{match_id}/replay

POST   /experiments
GET    /experiments/{experiment_id}
GET    /experiments/{experiment_id}/results
```

Stream match ID, tick and increasing sequence number with each update.
Ignore duplicate or stale messages. On a gap or reconnect, request a
full snapshot with its sequence number and resume from the next update.

## 17.2 Frontend screens

### Screen 1: Home

-   Create match.
-   Recent simulations.
-   Saved lineups.
-   Research experiments.

### Screen 2: Team selection

-   Select home club.
-   Select away club.
-   Select season.
-   Select competition.

### Screen 3: Lineup builder

-   Player search.
-   Position filters.
-   Starting XI.
-   Formation selection.
-   Player profile preview.
-   Validation for duplicate or incompatible selections.

### Screen 4: Tactical setup

-   Pressing.
-   Defensive line.
-   Build-up style.
-   Attacking width.
-   Formation.
-   Transition style.

### Screen 5: Match viewer

-   2D pitch.
-   22 players.
-   Ball.
-   Match clock.
-   Score.
-   Event timeline.
-   Pause and resume.
-   Speed controls.
-   Team statistics.

### Screen 6: Match report

-   Final score.
-   Player statistics.
-   xG.
-   Heatmaps.
-   Passing networks.
-   Key events.
-   Agent decisions.
-   Replay.

### Screen 7: Research dashboard

-   Experiment comparison.
-   Model versions.
-   Behavioural metrics.
-   Training curves.
-   Match outcome distributions.
-   Confidence intervals.

## 17.3 Visualization architecture

The renderer must consume authoritative simulation snapshots or events.

It must not calculate a different version of physics or independently
decide player movement.

The backend simulation remains authoritative.

------------------------------------------------------------------------

# 18. Development Roadmap

Build the project in milestones. Each milestone must have a testable
deliverable.

## Milestone 0: Repository and contracts

Tasks:

-   Create repository.
-   Set up Python environment.
-   Add code formatting and linting.
-   Add test framework.
-   Define typed player, ball, match, action, and event schemas.
-   Define coordinate conventions.
-   Define simulation configuration format.
-   Write architecture documentation.

Deliverable: A runnable project skeleton with validated data contracts.

## Milestone 1: Functional football engine

Tasks:

-   Implement pitch.
-   Implement 22 player states.
-   Implement ball state.
-   Implement movement.
-   Implement basic ball physics.
-   Implement possession.
-   Implement passing.
-   Implement shooting.
-   Implement goal detection.
-   Implement match clock.
-   Implement basic goalkeeper behaviour.
-   Implement simple baseline policies.

-   Collect simultaneous actions and run two basic tactical controllers.
-   Implement headless match execution.

Deliverable: A complete simplified match can run without a graphical
interface.

Acceptance tests:

-   Players remain within valid boundaries unless a restart is being
    resolved.
-   Ball movement follows the configured physics.
-   Possession changes correctly.
-   Goals are detected correctly.
-   Match clock advances deterministically.
-   Same seed and configuration reproduce the same result.
-   No illegal state transitions occur.

## Milestone 2: Basic 2D visualization

Tasks:

-   Render pitch.
-   Render goals.
-   Render players.
-   Render ball.
-   Render score and clock.
-   Render possession.
-   Render basic match events.
-   Add pause and speed controls.
-   Add replay from recorded snapshots or events.

Deliverable: A visible 2D match.

## Milestone 3: Real player data and profiles

Tasks:

-   Select a legally usable data provider.
-   Import one competition and season.
-   Normalize player identity.
-   Import season statistics.
-   Calculate per-90 metrics.
-   Calculate positional percentiles.
-   Add sample-size confidence.
-   Generate player profiles.
-   Store raw and derived data separately.
-   Add profile provenance.

Deliverable: Users can select real players and inspect their
season-specific profiles.

## Milestone 4: Player-specific utility AI

Tasks:

-   Implement player-conditioned utility scoring.
-   Add passing decisions.
-   Add shooting decisions.
-   Add dribbling decisions.
-   Add defensive decisions.
-   Add movement decisions.
-   Add role constraints.
-   Add team instructions.
-   Extend the two baseline controllers with profile-aware role instructions.

Deliverable: Different player profiles produce measurably different
behaviours in the same situation.

## Milestone 5: Behavioural imitation

Tasks:

-   Obtain event-level historical data.
-   Define contextual action labels.
-   Build training examples.
-   Create match-level or temporal splits.
-   Train action prediction models.
-   Evaluate action prediction.
-   Compare model distributions with real player distributions.
-   Integrate the model as a policy or policy prior.

Deliverable: A player-conditioned policy that learns from historical
actions.

## Milestone 6: Multi-agent reinforcement learning

Tasks:

-   Wrap the environment in a multi-agent API.
-   Define observations and action spaces.
-   Define reward components.
-   Implement parameter-shared actors.
-   Implement centralized critic.
-   Before training, benchmark a short rollout and update on target
    hardware. Record throughput, peak RAM and GPU memory, expected
    runtime and storage. Set step and time budgets, checkpoint regularly
    and reduce batch size or parallel matches if limits are exceeded.
-   Train MAPPO baseline.
-   Add player and role conditioning.
-   Add tactical instructions.
-   Run controlled experiments.
-   Save checkpoints and configurations.
-   Evaluate against non-learning baselines.

Deliverable: Agents learn coordinated behaviour through repeated
simulated matches.

## Milestone 7: Advanced football systems

Tasks:

-   Improve offside.
-   Improve foul and card rules.
-   Improve restarts.
-   Add substitutions.
-   Add fatigue.
-   Add tactical changes.
-   Add injuries only if the model is justified.
-   Improve goalkeeper behaviour.
-   Add advanced analytics.

Deliverable: A more complete and tactically expressive football
simulator.

## Milestone 8: Playable desktop application

Tasks:

-   Build PySide6 interface.
-   Build lineup builder.
-   Build formation editor.
-   Build tactical setup.
-   Integrate FastAPI.
-   Stream match state.
-   Add match controls.
-   Add player detail views.
-   Add match report.
-   Add replay.
-   Add research dashboard.

Deliverable: A usable desktop application powered by the same simulation
engine.

------------------------------------------------------------------------

# 19. Testing Strategy

Testing must cover physics, rules, agents, data, and learning.

## 19.1 Unit tests

Test:

-   Coordinate transformations.
-   Movement calculations.
-   Ball trajectories.
-   Possession changes.
-   Collision resolution.
-   Pass execution.
-   Shot execution.
-   Goal detection.
-   Match clock.
-   Boundary handling.
-   Player profile normalization.
-   Action validation.

## 19.2 Integration tests

Test:

-   22 agents in one environment.
-   Two tactical controllers.
-   Full match execution.
-   Event generation.
-   Replay consistency.
-   Data-to-profile pipeline.
-   Policy-to-engine integration.
-   API-to-simulation integration.

## 19.3 Simulation regression tests

Maintain fixed scenarios:

-   Unopposed pass.
-   Intercepted pass.
-   Shot at goal.
-   Goalkeeper save.
-   Ball crossing boundary.
-   Corner.
-   Throw-in.
-   Offside scenario.
-   Collision.
-   Fatigue-related movement change.

Expected outputs should be tested with tolerances where floating-point
physics is involved.

## 19.4 Performance tests

Measure:

-   Simulation steps per second.
-   Time per match.
-   Agent decision latency.
-   Memory usage.
-   Rendering frame rate.
-   Training throughput.
-   Number of matches per hour.

Do not optimize prematurely. Profile before rewriting modules or
introducing parallelism.

------------------------------------------------------------------------

# 20. Research Evaluation Framework

Evaluate three separate dimensions.

## 20.1 Simulation validity

Does the engine behave like a coherent football environment?

Metrics:

-   Physics stability.
-   Possession correctness.
-   Rule correctness.
-   Ball movement plausibility.
-   Player movement plausibility.
-   Match-state consistency.

## 20.2 Behavioural fidelity

Do agents resemble the players they represent?

Metrics:

-   Action distribution similarity.
-   Pass direction distribution.
-   Pass length distribution.
-   Dribble frequency.
-   Shot selection.
-   Shot location.
-   Movement heatmap similarity.
-   Positioning similarity.
-   Pressing patterns.
-   Role-specific action tendencies.

Possible statistical comparisons:

-   Jensen-Shannon divergence.
-   KL divergence where distributions are appropriately supported.
-   Earth Mover's Distance for spatial distributions.
-   Calibration and classification metrics for action prediction.
-   Correlation of player-level tendencies.

Do not rely on one metric.

## 20.3 Tactical performance

Do the agents work as teams?

Metrics:

-   Goals.
-   xG.
-   Possession.
-   Passing completion.
-   Progressive passing.
-   Defensive recoveries.
-   Pressing success.
-   Team compactness.
-   Chance creation.
-   Match outcome distribution.
-   Tactical response to opponent changes.

## 20.4 Required experiments

  -----------------------------------------------------------------------
  Experiment              Comparison              Main question
  ----------------------- ----------------------- -----------------------
  E1                      Generic vs              Does player identity
                          player-conditioned      matter?
                          agents                  

  E2                      Rule-based vs utility   Does contextual
                          AI                      decision-making help?

  E3                      Utility AI vs MAPPO     Does learning improve
                                                  coordination?

  E4                      No controller vs team   Does team-level
                          controller              guidance help?

  E5                      Statistics-only vs      Does behavioural data
                          statistics + behaviour  improve fidelity?

  E6                      Different reward        What is the
                          balances                fidelity-performance
                                                  trade-off?

  E7                      Shared policy vs        Does role conditioning
                          role-conditioned policy help?

  E8                      Seen players vs         Does the model
                          held-out players        generalize?
  -----------------------------------------------------------------------

Run many matches with different random seeds. Report averages,
variability, and confidence intervals.

A single match is not sufficient evidence.

Before testing, freeze the scenario set, seed list, sample size and
pass thresholds. Require zero illegal possession states and zero replay
mismatches. For realism, set acceptable ranges for shots, goals and
pass completion from comparable validation matches. On held-out data,
require all three simulated means within range and lower action
distribution divergence than a role-only baseline for fidelity claims.

------------------------------------------------------------------------

# 21. MVP Scope

Do not attempt the complete research platform immediately.

The first working version should contain:

-   22 player agents.
-   Two teams.
-   Two team controllers, initially simple.
-   A 2D pitch.
-   Player movement.
-   Ball physics.
-   Passing.
-   Shooting.
-   Dribbling.
-   Basic tackling and interception.
-   Goalkeepers.
-   Goals.
-   Match clock.
-   Basic match rules.
-   Headless execution.
-   Basic 2D visualization.
-   A small set of real player profiles.

Initially use rule-based and utility-based policies. Add imitation
learning and MAPPO only after the environment is stable.

## 21.1 Features to postpone

-   Full MAPPO training at the beginning.
-   LLM-based moment-to-moment decisions.
-   Complete football rule coverage.
-   Advanced injuries.
-   Complex substitutions.
-   3D rendering.
-   Distributed simulation infrastructure.
-   Large-scale multi-competition ingestion.

## 21.2 MVP acceptance criteria

The MVP is complete when:

1.  A user can select two teams.
2.  A valid starting XI can be constructed for each.
3.  The profiles are loaded from actual sourced data.
4.  All 22 agents participate in the same environment.
5.  Two team controllers provide instructions.
6.  Agents make decisions based on observations and profiles.
7.  The engine executes movement and ball physics.
8.  Goals and basic match events work.
9.  The match can run headlessly.
10. A 2D viewer can display the match.
11. Match events can be saved and replayed.
12. The same configuration and seed can reproduce the match.

------------------------------------------------------------------------

# 22. Critical Design Risks and Mitigations

## 22.1 Unrealistic physics

**Risk:** Agents learn to exploit the engine.

**Mitigation:** Build deterministic physics tests and validate
trajectories before RL.

## 22.2 Weak player identity

**Risk:** Every player behaves similarly despite different attributes.

**Mitigation:** Condition policies on player profiles and evaluate
behavioural distributions.

## 22.3 Statistics mistaken for behaviour

**Risk:** Season totals are treated as complete descriptions of
decision-making.

**Mitigation:** Use event-level and tracking data where available. Label
inferred traits as estimates.

## 22.4 Reward hacking

**Risk:** Agents maximize artificial reward rather than playing
football.

**Mitigation:** Use multiple reward components, ablations, behavioural
constraints, and human inspection.

## 22.5 Poor team coordination

**Risk:** All agents chase the ball or occupy the same space.

**Mitigation:** Add tactical controllers, role constraints, spatial
objectives, and team-level reward signals.

## 22.6 Training instability

**Risk:** Multi-agent training does not converge or policies become
unstable.

**Mitigation:** Start with a simple environment, parameter sharing,
curriculum learning, controlled opponents, and stable baselines.

## 22.7 Data licensing

**Risk:** The project cannot lawfully redistribute or use certain data.

**Mitigation:** Verify source terms before ingestion. Preserve
attribution and provenance.

## 22.8 Frontend and engine divergence

**Risk:** The displayed match differs from the backend state.

**Mitigation:** Render only authoritative backend state and events.

## 22.9 Overengineering

**Risk:** Too much time is spent on infrastructure before a match works.

**Mitigation:** Start with one process, one engine, one dataset, and one
playable match.

------------------------------------------------------------------------

# 23. Development Order: Exact Priority

Follow this order unless a test reveals a blocking dependency.

1.  Define coordinate system and typed state schemas.
2.  Build pitch and player state.
3.  Build ball state and movement physics.
4.  Implement possession.
5.  Implement pass and shot actions.
6.  Implement goals and match clock.
7.  Implement simple goalkeeper.
8.  Implement 22 baseline agents.
9.  Implement simultaneous action collection.
10. Implement basic tactical controllers.
11. Run headless matches.
12. Add 2D visualization.
13. Improve playback interpolation and add real player data ingestion.
    In the Pygame viewer, interpolate player and ball display positions
    between consecutive 20 Hz `PlaybackFrame` snapshots for 60 FPS playback.
    Keep simulation state and replay results unchanged. Allow at most
    one tick of display delay. Reset interpolation on seeks, restarts
    and period changes so the viewer never blends across a jump.
    Check smoothness at 0.25x and 0.5x and measure frame times at 1x and 4x.
14. Generate season-specific profiles.
15. Implement player-conditioned utility AI.
16. Add behavioural event data.
17. Train imitation models.
18. Evaluate behavioural fidelity.
19. Implement multi-agent API.
20. Implement MAPPO.
21. Run research experiments.
22. Add advanced rules and substitutions.
23. Build PySide6 interface.
24. Add analytics and research dashboard.
25. Package and document reproducible experiments.

------------------------------------------------------------------------

# 24. Engineering Standards

## 24.1 Code quality

-   Use type hints.
-   Use Pydantic or dataclasses for structured state.
-   Keep modules focused.
-   Avoid giant simulation classes.
-   Use configuration files for tunable parameters.
-   Keep policy logic separate from physics.
-   Keep rendering separate from state mutation.
-   Write unit tests alongside engine modules.
-   Use structured logging.
-   Document non-obvious physics and rule decisions.

## 24.2 Reproducibility

Every run must record:

-   Random seed.
-   Simulation version.
-   Configuration.
-   Player profile versions.
-   Policy versions.
-   Dataset versions.
-   Physics parameters.
-   Rule parameters.
-   Training checkpoint where relevant.

## 24.3 Performance

-   Use fixed timesteps.
-   Use NumPy for suitable vectorized operations.
-   Avoid unnecessary object creation in the hot simulation loop.
-   Profile before optimizing.
-   Separate rendering frequency from simulation frequency.
-   Use headless mode for training.
-   Consider parallel matches only after deterministic single-match
    execution works.

## 24.4 Documentation

Maintain:

-   README.
-   Architecture document.
-   Data source and license register.
-   Player profile schema.
-   Action-space documentation.
-   Reward-function documentation.
-   Simulation rules documentation.
-   API documentation.
-   Experiment protocol.
-   Model card for trained policies.

------------------------------------------------------------------------

# 25. Definition of Done

The project should not be described as a realistic player-replication
system merely because it uses real player names and season statistics.

Use the following progression for claims.

### Level 1: Player-statistics-driven simulation

The simulator uses real player statistics to configure attributes and
tendencies.

### Level 2: Player-conditioned behavioural simulation

Policies use player profiles to produce differentiated decisions.

### Level 3: Data-trained player behaviour

Models are trained on historical player actions and evaluated on
held-out data.

### Level 4: Coordinated multi-agent learning

Agents learn coordinated team behaviour through multi-agent training.

### Level 5: Validated player-style replication

The simulator demonstrates measurable similarity to real-world player
behaviour on held-out matches or seasons, while retaining plausible
football dynamics.

Only claim the level that the implementation and evaluation actually
support.

------------------------------------------------------------------------

# 26. First Development Sprint

The first sprint should produce a running football engine, not a trained
AI model.

## Tasks

1.  Create the repository and Python environment.
2.  Create `simulation/`, `agents/`, `tactics/`, and `tests/`.
3.  Define `PlayerState`, `BallState`, `WorldState`, `Action`, and
    `MatchEvent`.
4.  Implement a 105 m × 68 m pitch.
5.  Initialize 22 players in a basic formation.
6.  Implement movement and speed limits.
7.  Implement ball movement and friction.
8.  Implement possession.
9.  Implement one pass action.
10. Implement one shot action.
11. Implement goal detection.
12. Implement a match clock.
13. Add a basic goalkeeper, baseline agents, simultaneous action
    collection and two simple controllers in the order given in §23.
14. Run a short headless match.
15. Add tests for the above.

## Sprint deliverable

A deterministic, headless 22-player simulation in which players can
move, pass, shoot, and score.

Do not begin MAPPO until this deliverable is reliable.

------------------------------------------------------------------------

# 27. Final Architecture Decisions

The following decisions are the recommended defaults for the project.

  -----------------------------------------------------------------------
  Decision                            Selected approach
  ----------------------------------- -----------------------------------
  Project objective                   Research platform and playable
                                      simulation

  Match format                        11 vs 11

  Environment                         Shared 2D football environment

  Pitch                               105 m × 68 m nominal dimensions

  Backend                             Python

  Simulation                          Custom NumPy-based engine

  Frontend                            PySide6

  Initial visualization               Pygame

  API                                 FastAPI

  Database                            PostgreSQL

  Bulk data                           Parquet

  Player modelling                    Season statistics + behavioural
                                      data

  Player decisions                    Rule-based first, then utility AI

  Behaviour learning                  Imitation learning

  Advanced learning                   MAPPO

  Multi-agent paradigm                Centralized Training, Decentralized
                                      Execution

  Coordination                        Two team-level tactical controllers

  Player policies                     Parameter-shared and
                                      player-conditioned initially

  LLM role                            Optional high-level explanations
                                      and tactical configuration

  Training mode                       Headless

  Evaluation                          Simulation validity + behavioural
                                      fidelity + tactical performance

  Initial data scope                  One legally usable competition and
                                      season

  Initial product scope               Select lineups, configure tactics,
                                      simulate and replay
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 28. Final Project Vision

The finished system should let a user select two teams, build their
starting elevens, and simulate a match in which each player has a
distinct data-driven identity.

The player agents should make local decisions based on their own
characteristics and the evolving match situation. The two tactical
controllers should coordinate team-level strategy. The shared engine
should determine what physically happens on the pitch.

The research platform should then make it possible to test whether
player-specific data and learned behavioural patterns improve realism,
whether team controllers improve coordination, and whether multi-agent
reinforcement learning improves tactical performance.

The central technical contribution is not the presence of 22 agents by
itself. It is the ability to combine:

1.  Real-world player modelling.
2.  Player-conditioned decision-making.
3.  Hierarchical team coordination.
4.  Multi-agent learning.
5.  A reproducible physics-based football environment.
6.  Quantitative behavioural and tactical evaluation.

**Build the environment first, establish credible baselines second,
model real players third, and introduce advanced learning only when the
system can measure whether it is improving.**

That order is the safest route to a project that is both playable and
scientifically defensible.
