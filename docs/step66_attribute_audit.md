# Player Attribute Mapping Audit & Fixes (Step 66)

Audited the full pipeline: `RawSeasonStatsRecord` → `PlayerFeatureRow` → `PlayerProfile` (`generator.py` / `evidence.py` / `espn_top5.py`) → `PlayerConditioningVector` (`conditioning.py`) → `UtilityPolicy` / `SimulationEngine`.

## 1. Issues Reproduced & Fixed
1. **`shooting` vs `finishing` mismatch (Step 59 bug):**
   - `extract_conditioning_vector()` previously read only `technical["finishing"]`, silently defaulting to the positional prior when `technical["shooting"]` was provided.
   - **Fix (`player_model/embeddings/conditioning.py`):** Added `_populate_profile_sources()` which maps `technical["shooting"]` → `finishing` only when `finishing` is absent/`None` (canonical `finishing` always wins when both exist), maps `technical["defending"]` → `tackling` when absent, and resolves `stamina_rating` from `physical["stamina_proxy"]` or `physical["stamina"]`.
2. **`profile.defensive` dropped in evidence & conditioning:**
   - `build_profile_with_evidence()` (`player_model/profiles/evidence.py`) overwrote pre-existing `profile.defensive` keys with `None` when `profile.technical` lacked them, and `extract_conditioning_vector()` ignored `profile.defensive`.
   - **Fix:** Preserved `profile.defensive` entries as fallbacks in both `evidence.py` and `conditioning.py` without ever overwriting an explicit `profile.technical` measurement.
3. **Direct measurements vs role priors in ESPN `2026/27` collector:**
   - `player_model/ingestion/espn_top5.py` previously copied role priors into `technical`/`physical`, making estimates look like direct measurements.
   - **Fix:** Stored unmeasured fields as `None` inside `technical`/`physical` and placed role priors exclusively in `role_policy_defaults`. Re-ran `collect_step65_top5_players.py` (`322` profiles across `10` clubs in `5` leagues, `replay_matched: true`).

## 2. Canonical Attribute Mapping Table
| Category | Canonical Profile Field | Accepted Alias | Scale | Consumed By | Missing-Value Behaviour |
| --- | --- | --- | --- | --- | --- |
| Passing | `technical["passing"]` | — | `[0, 1]` | `UtilityPolicy`, `SimulationEngine._player_skills` | Role default (`defaulted_fields`) |
| Finishing | `technical["finishing"]` | `technical["shooting"]` | `[0, 1]` | `UtilityPolicy` (`shoot_finishing_weight=0.45`) | Role default (`defaulted_fields`) |
| Dribbling | `technical["dribbling"]` | — | `[0, 1]` | `UtilityPolicy`, `compute_controlled_touch`, `compute_first_touch_error_m` | Role default / `first_touch_default_skill=0.65` |
| Defending | `technical["tackling"]`, `technical["interception"]` | `defensive.*`, `technical["defending"]` | `[0, 1]` | `UtilityPolicy` (`tackle_skill_weight`) | Role default (`defaulted_fields`) |
| Physical | `physical["pace"]`, `physical["stamina_proxy"]` | `physical["stamina"]` | `[0, 1]` | `UtilityPolicy` (`dribble_pace_weight`, `intercept_pace_weight`) | Role default (`defaulted_fields`) |
| Goalkeeping | `goalkeeping["shot_stopping"]` | — | `[0, 1]` | `evidence.py` (`rating_evidence["goalkeeping"]`, flagged `is_estimate=True` w/ `no_gk_psxg_save_feed`) | `None` / prior |

## 3. Verified Sensitivity & Regressions (`tests/unit/test_step66_attribute_mappings.py`)
- `technical["shooting"]` (`0.30` → `0.95`): `cond.finishing` shifts `0.30 → 0.95`, marked in `sourced_fields`, and strictly raises `shoot` utility.
- `passing`, `dribbling`, `pace`, `tackling` (`0.30` → `0.95`): each strictly increases its intended candidate utility (`pass`, `dribble`, `tackle`).
- v2 physics execution (`0.30` → `0.95` skill): strictly tightens `compute_controlled_touch` distance and reduces `compute_first_touch_error_m`.
- Missing fields stay exclusively in `defaulted_fields` and out of `sourced_fields`.
