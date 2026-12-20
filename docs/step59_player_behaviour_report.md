# Individual Player Behavioural Differences Evaluation (Step 59)

Run via `python -m scripts.run_step59_player_behaviour_eval` (`experiments/results/step59_player_behaviour_eval.json`).

## 1. Controlled Same-State Utility Comparison (`home_09` at `x=86m, y=34m`, `4-3-3 vs 4-4-2`)
- Base player profile: `Alejandro Grimaldo García` (`id=10336`, `lb`)
- **Passing sensitivity (intended direction):**
  - `passing=0.95`: `pass` utility = **`0.4427`**
  - `passing=0.40`: `pass` utility = **`0.2502`** (delta **`+0.1925`**)
- **Finishing key mismatch discovered:** modifying `attributes["shooting"]` left `finishing=0.5695` (positional prior) with `defaulted_fields_count=1`, because `extract_conditioning_vector()` reads `"finishing"` rather than `"shooting"`. Both profiles scored `shoot=0.8992` and chose `shoot`.

## 2. Real-Profile Physical Execution Sensitivity (`physics_config_version=2.0.0`, `6 m/s` run)
| Player | Real `dribbling` | Sample Conf | Dribble Touch Dist (m) | First-Touch Error (`16 m/s`) (m) |
| --- | ---: | ---: | ---: | ---: |
| `Maximilian Mittelstädt` (`12407`) | `0.5533` | `0.1784` | **`0.9389`** | **`1.0778`** |
| `Alejandro Grimaldo García` (`10336`) | `0.4354` | `0.2383` | `1.0032` | `1.2005` |

## 3. Uncertainty & Limitations
- Saved `statsbomb_9_281` sample confidences are low (`0.1784–0.2383`, only 2 matches), so attribute differences remain modest without extreme outliers.
- Follow-up: align `"shooting"` / `"finishing"` naming in profile generation and conditioning extraction, and re-run multi-seed match-level comparisons once larger multi-match cohorts are ingested.
