# Simulation Rules Documentation (§13, §14, §24.4)

Authoritative rules execute deterministically inside `SimulationEngine._run_rules_and_clock` (`simulation/engine.py`) under `RulesConfig` (`simulation/config.py`, mirrored in `configs/simulation_default.yaml`):

1. **Pitch Geometry (`simulation/pitch.py`)**: `105.0 m x 68.0 m` Cartesian frame, origin `(0, 0)` bottom-left, `+x` East, `+y` North, `height >= 0`. Home attacks `+x` in `FIRST_HALF` and swaps ends in `SECOND_HALF`.
2. **Goals (`simulation/rules/goals.py`)**: Whole-ball crossing of goal line between posts (`7.32 m`) and below crossbar (`2.44 m`) triggers a single `GOAL` event and `KICK_OFF` stoppage.
3. **Boundaries (`simulation/rules/boundaries.py`)**: Sideline exits trigger `THROW_IN`; goal-line exits outside the mouth trigger `GOAL_KICK` or `CORNER_KICK` based on last touch team.
4. **Law 11 Offside (`simulation/rules/offside.py`)**: Offside line is `max(halfway_x, ball_att_x, second_last_defender_x)` in the attacking frame. Open-play passes/clearances/shots record `PendingOffsideState` (excluding `GOAL_KICK`, `THROW_IN`, `CORNER_KICK`, `KICK_OFF`); active touch/control by a flagged attacker triggers `OFFSIDE` + defending `FREE_KICK`.
5. **Law 12/14 Fouls, Cards & Penalties (`simulation/rules/fouls.py`)**: Deterministic SHA-256 probability/severity rolls over active `TackleAction` and high-speed collisions issue `FOUL`, optional `CARD` (`YELLOW`, `SECOND_YELLOW_RED`, `RED` setting `PlayerAvailability.SENT_OFF`), and either `FREE_KICK` or defending-box `PENALTY` at the `11.0 m` spot.
6. **Law 3 Substitutions (`simulation/rules/substitutions.py`)**: Quota-checked (`max_substitutions_per_team=5`), stoppage/half-time swaps moving outgoing players to `substituted_players` (`SUBSTITUTED`) and incoming bench players into `players`, keeping active `WorldState.players <= 22` and full replay parity via `bench_agents`.
7. **Clock & Periods (`simulation/rules/periods.py`)**: Advances fixed `0.05 s` ticks, manages stoppage time, transitions `FIRST_HALF -> HALF_TIME -> SECOND_HALF -> FULL_TIME`.
