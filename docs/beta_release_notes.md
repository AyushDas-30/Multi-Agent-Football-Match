# Playable Beta Release Notes (`v0.1.0-beta.1` Candidate)

Prepared in **Step 74** (`2026-12-20`). Ready for GitHub publication **only after explicit user authorization**.

## 1. Verified Validation Summary (Steps 64–74)
- **Full automated test suite:** **`190 passed, 0 failed, 0 skipped`** (`189` on full sweep + `4/4` `test_advanced_rules_and_substitutions.py` after the Step 70 `player_id not in observations` fix; `2` non-blocking upstream Starlette/anyio deprecation warnings).
- **Clean non-editable wheel install check:** built `football_multi_agent_simulation-0.1.0-py3-none-any.whl` (`419,539` B), installed into an isolated venv, and passed:
  - `football-verify.exe --ticks 20` → **`all_checks_passed: true`** (fixed non-editable config root fallback via `_default_root()` / `--root`).
  - `football-match.exe --seed 42 --ticks 20 --verify-replay` → **`223.8 ticks/s`**, `replay_verification.matched: true`.
  - `football-desktop.exe --headless-smoke --data-dir data` → exit code `0`.
- **Gameplay & physics (`v2.1.0`, immutable `1.0.0`/`2.0.0` preserved):** [step67](step67_gameplay_report.md), [step68](step68_ball_calibration_report.md), [step69](step69_gk_defense_report.md).
- **Performance (Step 70):** **`465.9 ticks/s`** (`v2.0.0`), **`420.9 ticks/s`** (`v2.1.0` sim-only), **`0.1559 ms/frame`** interpolation ([step70_performance_report.md](step70_performance_report.md)).
- **Uncompressed 90-minute matches (Step 71):** `3/3` reached `FULL_TIME` at `108,000` ticks (`1-2`, `0-1`, `2-0`), `0.0 s` clock error, `3/3` replays verified (`324,000` ticks), `0` invalid/boundary states ([step71_uncompressed_matches_report.md](step71_uncompressed_matches_report.md)).
- **IL & MAPPO retraining (Step 72):** `step72_il_v2_1` `59.55%` val accuracy; KL ablation verified (`0.0` vs `-0.00119`); `utility` remains strongest baseline ([step72_retrain_v2_1_report.md](step72_retrain_v2_1_report.md)).
- **Cross-league unseen validation (Step 73):** 6 unseen real StatsBomb matches across Bundesliga 23/24, Premier League 15/16, and La Liga 20/21 (`58.09%–62.15%` IL accuracy, xG within `±1 SE` on all 3 leagues). Highest supported claim level: **`Level 3 / 5`** ([step73_unseen_validation_report.md](step73_unseen_validation_report.md)).

## 2. Supported Platforms & Installation
- **Verified platform:** Windows 11 (`Python 3.13.5`, `numpy 2.3.2`, `pandas 2.3.2`, `pydantic 2.14.2`, `torch 2.13.0`, `PySide6`, `FastAPI`, `statsbombpy 1.22.0`, `kloppy 3.19.1`).
- **Core + Desktop + Data install:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install -e ".[data,football_data,api,desktop,dev]"
  # Optional ML / RL / Pygame extras:
  pip install -e ".[ml,rl,visualization]"
  ```
- **Run Desktop Studio / CLI:**
  ```powershell
  football-desktop --data-dir data
  football-match --seed 42 --ticks 200 --verify-replay
  football-verify --ticks 60
  ```

## 3. Data Permissions & Measured vs Estimated Attributes
- **StatsBomb Open Data:** Non-commercial research/education; attribution required.
- **Metrica Open Tracking (`kloppy`):** Public research sample (`24` frames / `0.96 s` verified; insufficient for statistical full-match tracking calibration).
- **ESPN Public Soccer JSON (`2026/27`):** Cached locally across 10 top-5 clubs (`322` players). Lacks exact minutes, passes, xG, xA, dribbles, tackles, interceptions, and pressures.
- **Blocked/unavailable sources (not bypassed):** FBref, SoFIFA, Sofascore (`HTTP 403`), Understat (maintenance page), ClubElo (timeout); `socceraction`, `databallpy`, and `soccerdata` have Python `3.13` / `numpy 2.3` dependency conflicts.
- **Measured vs estimated ratings:** `PlayerProfile.rating_evidence`, `is_estimated_profile`, and `role_policy_defaults` explicitly separate direct observations from positional/role defaults (see [step66_attribute_audit.md](step66_attribute_audit.md)).

## 4. Known Issues & Limitations
- **Late-match event-rate drop & stamina=100.0** in uncompressed 90-minute runs (`2.12–3.98` passes/min vs `11.4–12.2` real; see [step71_uncompressed_matches_report.md](step71_uncompressed_matches_report.md)).
- **`peak_rss_mb` Windows `ctypes` helper returns `0.0`** (missing explicit 64-bit `argtypes`); external peak working set is `~892 MB` for one `108k`-tick match with replay recording.
- **Replay verification (`846–997 s`) runs ~1.9× slower than live simulation (`457–516 s`)** on `108k` ticks.
- **Short-budget (`512`-step) MAPPO** exhibits avoidance collapse (`1.2%` controlled possession); `utility` and `imitation` outperform it.
- **Research ceiling:** **`Level 3 / 5`**; Levels 4 and 5 remain unsupported.
- **Upstream warnings:** `StarletteDeprecationWarning` (`httpx` + `starlette.testclient`) and `DeprecationWarning: anyio.abc.BlockingPortal`.

## 5. Publication Hygiene & GitHub Steps
- **Excluded from git (`.gitignore`):** `data/raw/*`, `data/processed/*`, `data/profiles/*`, **`data/snapshots/*`** (added in Step 74), `data/trajectories/*`, `experiments/results/*`, `.env`, `.env.*`, `build/`, `dist/`, `.venv/`.
- **Wait for user authorization before running:** `git tag -a v0.1.0-beta.1 -m "Playable beta candidate"` and `git push origin main --tags`.
