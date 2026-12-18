# Action Space Documentation (§9, §11.4, §24.4)

## Simulation Engine Actions (`simulation/actions/schemas.py`)

All 22 agents emit validated typed `Action` models on the 4-tick decision cadence (20 Hz simulation tick = `0.05 s`):

| ActionType | Key Parameters | Lifecycle (prep / exec / recovery) | Role Permission |
|---|---|---|---|
| `move` | `direction`, `intensity` | `0 / 1 / 0` | All |
| `hold` | — | `0 / 1 / 0` | All |
| `dribble` | `direction`, `intensity` | `0 / 1 / 0` | All |
| `press` | `target_player_id` | `0 / 1 / 0` | All |
| `intercept` | `target_position` | `0 / 1 / 1` | All |
| `pass` | `target_position`, `target_player_id`, `power`, `pass_type` | `1 / 1 / 2` | All |
| `shoot` | `direction`, `power`, `shot_type` | `2 / 1 / 3` | All |
| `clear` | `direction`, `power` | `1 / 1 / 2` | All |
| `tackle` | `target_player_id`, `timing_tick` | `1 / 2 / 4` | All |
| `goalkeeper` | `kind` (`catch`/`parry`/`dive`/`distribution`), target/direction | `0 / 1 / 0` | `GK` only |

Action legality is enforced authoritatively by `simulation/actions/validation.py` and role-restricted via `simulation/actions/role_space.py`.

## Multi-Agent Discrete RL Action Space (`agents/policies/rl_policy.py`)

`RLActionChoice` maps 12 tactical choices (`HOLD`, `MOVE_TO_ANCHOR`, `MOVE_TO_BALL`, `SUPPORT_RUN`, `PASS_SAFE`, `PASS_PROGRESSIVE`, `DRIBBLE_FORWARD`, `SHOOT`, `CLEAR`, `PRESS`, `INTERCEPT`, `TACKLE`) with dynamic action masking (`compute_rl_action_mask`) and deterministic decoding (`decode_rl_action`) back into engine `Action` commands.
