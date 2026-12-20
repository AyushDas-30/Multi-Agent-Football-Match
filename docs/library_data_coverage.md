# Library Data Collection & Feature Coverage (Steps 52 & 64)

Updated `2026-12-20` with verified live installation and retrieval checks (`scripts/validate_step64_libraries.py`, saved to `experiments/results/step64_library_validation.json`). Paid commercial APIs and predefined club databases are excluded.

## 1. Environment Library Status (Python `3.13.5`, `numpy 2.3.2`, `pandas 2.3.2`, `pydantic 2.14.2`, `pytest 9.2.0`)

| Library | Installed | Version | Install / Compatibility Notes |
| --- | :---: | --- | --- |
| `statsbombpy` | **Yes** | `1.22.0` | Clean install (`pip install -e ".[football_data]"`), zero downgrades |
| `kloppy` | **Yes** | `3.19.1` | Clean install (`pip install -e ".[football_data]"`), zero downgrades |
| `soccerdata` | No | `2026.43.0` | Pulls `seleniumbase` (anti-bot browser automation) and downgrades `pytest 9.2.0 -> 9.1.1`; not installed in primary env |
| `socceraction` | No | `1.5.3` | PyPI requires `python <3.13,>=3.9`, `numpy<2.0`, `lxml<5.0` — incompatible with Python `3.13.5` (requires separate Python `3.12` venv) |
| `databallpy` | No | `0.8.1` | Pins `numpy<2.3.0` and `pyarrow<23.0` on Python `3.13` — conflicts with `numpy 2.3.2` (requires separate venv if desired) |

## 2. Verified Live Source Access & Permissions (`2026-12-20`)

| Source | Access Result | Real Sample Verified | License / Terms & Notes |
| --- | --- | --- | --- |
| **StatsBomb Open Data** (`statsbombpy 1.22.0`) | **Accessible (OK)** | `80` competition-seasons (`29` top-5 entries incl. `1. Bundesliga 2023/2024`: `34` matches, `La Liga 2004–2021`, `Ligue 1 2015–2023`, `Premier League 2003/04 & 2015/16`, `Serie A 1986/87 & 2015/16`); match `3895292` lineups fetched in `2.4 s` | StatsBomb Open Data Public License (non-commercial research/education; attribution required) |
| **Metrica Open Tracking** (`kloppy 3.19.1`) | **Accessible (OK)** | `match_id=1`, `24` frames @ `25 Hz`, `22` players + ball on normalized `105×68` pitch (`3.3 s`) | Public research sample data (limited match count) |
| **ESPN Public Soccer JSON** (`site.api.espn.com`) | **Accessible (HTTP 200 JSON)** | `2026-27` top-5 league rosters + `?enable=stats` (`appearances`, `subIns`, `totalGoals`, `goalAssists`, `totalShots`, `shotsOnTarget`, `offsides`, `foulsCommitted`, `foulsSuffered`, `yellowCards`, `redCards`, `ownGoals`, GK `saves`/`shotsFaced`/`goalsConceded`) | Public web JSON; cache locally & throttle requests. Lacks exact `minutes_played`, passes, xG, xA, dribbles, tackles, interceptions, pressures, aerial duels |
| **Understat** | **Unavailable (Maintenance)** | `HTTP 200` returning `/css/errors.css` (`"We will come back soon"`); `getLeagueData` returned empty body | Retry when site resumes; no data fabricated |
| **FBref** | **Blocked (`HTTP 403`)** | `cf-mitigated: True` (Cloudflare anti-bot gate) | Not bypassed |
| **SoFIFA** | **Blocked (`HTTP 403`)** | `cf-mitigated: True` (Cloudflare anti-bot gate) | Not bypassed (also note SoFIFA values are EA game ratings, not measurements) |
| **Sofascore** | **Blocked (`HTTP 403`)** | JSON `403` | Not bypassed |
| **ClubElo API** | **Timeout** | `ConnectTimeout` on `http://api.clubelo.com/2026-12-01` | Retry when reachable |

## 3. Verified Local Dataset Coverage (`data/processed/statsbomb_9_281`)
- **Scale:** `2` matches, `51` players, `7,553` events across `3` clubs (`Bayer Leverkusen`, `Union Berlin`, `VfB Stuttgart`), `3` GKs (`Frederik Rønnow`, `Alexander Nübel`, `Lukáš Hrádecký`).
- **100.0% non-null:** `goals`, `assists`, `shots`, `xg`, `passes_attempted`, `passes_completed`, `progressive_passes`, `dribbles_attempted`, `tackles`, `interceptions`, `pressures`.
- **0.0% (explicitly `None`):** `xa`, `aerial_duels`, `rating_evidence_present` (pre-Step-29 saved cohort).

## 4. Feature Coverage Matrix (§52.2)

| Area | Feature | Source | Formula / Field | Kind | Availability |
| --- | --- | --- | --- | --- | --- |
| Passing | Forward / lateral / backward, short / long, under pressure, progressive, final-third / box entries | StatsBomb Open Data events | `dx = end_x_m - start_x_m`, distance, `under_pressure` | `derived_event` | Historical events |
| Dribbling & carrying | Carries vs take-ons, progressive carry distance | StatsBomb Open Data events | `Carry` vs `Dribble` (kept separate) | `derived_event` | Historical events |
| Shooting | Shots, goals, on-target, xG / shot | StatsBomb Open Data / ESPN (`shots`/`goals`/`SoT` only) | `sum(xg)/shots` (`None` if xG absent) | `direct` | Current (ESPN counts) / historical (xG) |
| Defending | Tackles, interceptions, pressures, fouls, cards | StatsBomb Open Data / ESPN (fouls & cards only) | event counts / 90 (`minutes_played > 0` only) | `direct` | Historical (full) / current (discipline) |
| Goalkeeping | Saves, shots faced, goals conceded | ESPN `2026-27` / StatsBomb | `goalKeeping` category | `direct` | Current (`PSxG` unavailable) |
| Movement & off-ball | Continuous sprint speeds & line height | `kloppy` Metrica sample | `25 Hz` player coordinates | `direct` | Sample matches only (not linked to `2026-27` players) |
| Game ratings | SoFIFA pace/stamina | SoFIFA | EA rating | `game_rating` | Blocked (`HTTP 403`) |

## 5. Caching & Offline Recovery
- All downloaded snapshots are written via `DataSnapshotSyncManager` with `.activation_journal.json` rollback and `*.prev.json(.gz)` backups.
- When any upstream source fails or `offline=True` is passed, cached snapshots remain readable and search responses flag `offline_mode=True, limited_coverage=True` (verified in `tests/unit/test_step64_libraries_and_cache.py`).

## 6. Reproducible Installation Commands
```powershell
# Compatible with Python 3.13.5 / numpy 2.3.2:
pip install -e ".[data,football_data]"

# Separate virtualenv required for incompatible libraries:
# - socceraction 1.5.3: Python 3.12 + numpy<2.0 + lxml<5.0
# - databallpy 0.8.1: numpy<2.3.0 + pyarrow<23.0
# - soccerdata 2026.43.0: pulls seleniumbase and pins pytest<9.2
```
