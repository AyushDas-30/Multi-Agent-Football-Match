# xG Model Card — `logistic_xg_v1`

- **Source**: `statsbomb_open_data:1. Bundesliga_2023/2024`
- **Training seasons**: 1. Bundesliga 2023/2024
- **Data cutoff**: `2026-12-17T20:33:00.126873+00:00`
- **Sample count**: `54`
- **Observed goal rate**: `0.0926`
- **Mean predicted xG**: `0.0926`
- **Brier score**: `0.0815`
- **Log loss**: `0.282`
- **L2 penalty**: `0.5`
- **Intercept**: `-1.4613`
- **Artifact SHA-256**: `710081587164eed0495b1b3e70dba817b239d39184eefc8799468d28ad948efe`

## Feature Definitions

| Feature | Coefficient | Definition |
|---|---:|---|
| `distance_m` | `-0.0647` | Euclidean distance from shot coordinates to center of target goal mouth (metres). |
| `goal_angle_rad` | `1.2607` | Visible horizontal opening angle between the two goalposts from shot position (radians). |
| `is_open_play` | `-0.2505` | 1.0 if shot occurs in open play; 0.0 for penalty or direct free kick. |
| `is_header` | `-1.5586` | 1.0 if body_part is head; 0.0 otherwise. |
| `under_pressure` | `-0.3244` | 1.0 if shot is taken under defender pressure; 0.0 otherwise. |
| `gk_close_bonus` | `0.4` | 1.0 if goalkeeper distance exceeds 12 m (exposed goal heuristic); 0.0 otherwise. |

## Reliability Calibration Bins

| Bin Range | Shots | Mean Predicted xG | Observed Goal Rate |
|---|---:|---:|---:|
| `0.00–0.05` | `16` | `0.0389` | `0.0000` |
| `0.05–0.15` | `29` | `0.0872` | `0.1034` |
| `0.15–0.30` | `8` | `0.1837` | `0.2500` |
| `0.30–0.60` | `1` | `0.3788` | `0.0000` |
