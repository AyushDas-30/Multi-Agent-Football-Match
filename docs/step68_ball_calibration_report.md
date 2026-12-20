# Ball Physics Calibration Report (Step 68)

Run via `python -m scripts.run_step68_ball_calibration` (`experiments/results/step68_ball_calibration.json`).

## 1. Root Causes Identified in `v1.0.0` / `v2.0.0`
1. **Weak linear drag (`ball_air_drag_per_s = 0.05`) and no vertical drag:** High-speed lofted kicks retained almost all kinetic energy in flight (`94.7%–99.5%` retained at every bounce).
2. **Zero horizontal bounce damping:** On ground impact, `_step_airborne_ball` reflected `vz` by `bounce_coefficient = 0.6` while keeping `100%` of horizontal `(vx, vy)`.
3. **Uncalibrated settle branch:** When `bounced_height <= 0.0`, `_step_airborne_ball` skipped ground rolling friction.
4. **Stuck `IN_FLIGHT` state:** After a lofted ball bounced down and stopped completely on the ground (`vx = vy = vz = 0`), `possession_state` remained `in_flight` indefinitely instead of transitioning to `free`.

## 2. Versioned `v2.1.0` Calibration Parameters (`PHYSICS_VERSION_V2_1 = "2.1.0"`)
`1.0.0` and `2.0.0` stay immutable so all legacy replays match bit-for-bit.
- `ball_ground_friction_mps2`: `2.5` → **`2.8 m/s²`** (dry/normal turf)
- `ball_air_drag_per_s`: `0.05` → **`0.0`** (superseded by quadratic drag in `v2.1.0`)
- `ball_air_drag_quadratic_per_m`: `0.0` → **`0.010 m⁻¹`** (FIFA Size-5 ball: $m = 0.43\text{ kg}$, $r = 0.11\text{ m}$, $\rho = 1.225\text{ kg/m}^3$, $C_d \approx 0.19$)
- `ball_air_drag_vertical_enabled`: `False` → **`True`**
- `bounce_coefficient`: `0.60` → **`0.45`**
- `ball_bounce_horizontal_damping`: `1.00` → **`0.85`**
- `use_calibrated_bounce_friction`: `False` → **`True`**
- `settle_in_flight_ball_to_free`: `False` → **`True`**

## 3. Before-and-After Trajectory Measurements
| Scenario | `v2.0.0` Dist (m) | `v2.1.0` Dist (m) | `v2.0.0` Time (s) | `v2.1.0` Time (s) | `v2.0.0` Bounces | `v2.1.0` Bounces | `v2.1.0` 1st Bounce (m) | `v2.0.0` → `v2.1.0` Impact Energy Retained | `v2.0.0` → `v2.1.0` Final State |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Short pass (`12 m/s`) | 28.65 | **25.56** | 4.80 | **4.30** | 0 | 0 | — | — | `free` → `free` |
| Medium pass (`18 m/s`) | 64.58 | **57.63** | 7.20 | **6.45** | 0 | 0 | — | — | `free` → `free` |
| Through ball (`20 m/s`) | 79.75 | **71.18** | 8.00 | **7.15** | 0 | 0 | — | — | `free` → `free` |
| Cross (`20 m/s, vz=8`) | 125.40 | **45.36** | 10.55 | **4.80** | 6 | **3** | 26.81 | `[0.901..0.995]` → **`[0.627, 0.692, 0.711]`** | `in_flight` → **`free`** |
| Long lofted pass (`22 m/s, vz=6`) | 132.37 | **45.23** | 10.60 | **4.95** | 5 | **3** | 23.24 | `[0.947..0.994]` → **`[0.663, 0.698, 0.713]`** | `in_flight` → **`free`** |
| Lofted shot (`30 m/s, vz=4.5`) | 205.13 | **55.75** | 12.00 | **5.45** | 5 | **3** | 23.70 | `[0.980..0.995]` → **`[0.691, 0.704, 0.711]`** | `in_flight` → **`free`** |

- **Max heights (`v2.1.0`):** cross `2.93 m`, long lofted pass `1.67 m`, lofted shot `0.94 m`.
- **Controlled dribble touch (6 m/s):** high skill (`0.9`) = **`0.750 m`**, low skill (`0.3`) = **`1.077 m`** (unchanged).
- **First-touch error (`16 m/s`):** high skill/open = **`0.642 m`**, low skill/pressured/fatigued = **`1.945 m`** (unchanged).
- **Deflection (`20 m/s` into stationary CB):** rebound speed = **`10.05 m/s`**, state = **`free`**.

## 4. Replay Regressions
- `saved_step35_v1_replay_matched`: **`true`**
- `live_1.0.0_replay_matched`: **`true`**
- `live_2.0.0_replay_matched`: **`true`**
- `live_2.1.0_replay_matched`: **`true`**
