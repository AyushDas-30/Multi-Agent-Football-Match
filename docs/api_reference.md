# API Reference (§17.1, §24.4)

Run the FastAPI service with `python -m backend.main --host 127.0.0.1 --port 8000` (or `football-api`).

## Catalog Endpoints (`backend/api/routes/catalog.py`)
- `GET /competitions` — List competitions with seasons, team counts, and player counts.
- `GET /seasons?competition=` — List seasons optionally filtered by competition.
- `GET /teams?competition=&season=` — List clubs with player counts (`profiles` or `baseline`).
- `GET /teams/{team_id}/players?competition=&season=&position=&search=` — Search/filter club squad (`GK`, `DEF`, `MID`, `FWD`).
- `GET /players/{player_id}` — Detailed profile (`technical`, `physical`, `tactical`, `behaviour`, attributes, provenance).
- `GET /players/{player_id}/seasons` — Season-level stats records for a player.

## Match & Analytics Endpoints (`backend/api/routes/matches.py`, `analytics.py`)
- `POST /matches/preview` — Validate two teams, 11-slot formations, duplicate IDs, and GK placement.
- `POST /matches` — Create a simulated match session (`seed`, `policy_variant`, tactics, lineups, optional `auto_start`).
- `GET /matches` / `GET /matches/{match_id}` — List or inspect active/completed matches.
- `POST /matches/{match_id}/pause` | `/resume` | `/stop` | `/step` | `/speed?speed=` | `/tactics`
- `GET /matches/{match_id}/events` — Ordered `MatchEvent` timeline.
- `GET /matches/{match_id}/statistics` — Live/final team and 22-player contribution stats.
- `GET /matches/{match_id}/analytics` — §15 `MatchAnalyticsReport` (calibrated logistic xG/xA, heatmaps, passing networks, shot map, role-aware player ratings).
- `GET /matches/{match_id}/replay` — Serializable `MatchReplay` bundle verifiable via `replay_recorded_match`.
- `GET /matches/{match_id}/snapshot` — Full authoritative `MatchStreamMessage` snapshot (`is_snapshot=true`).

## Experiment Endpoints (`backend/api/routes/experiments.py`)
- `GET /experiments` — List saved suite/run experiment records (`suite_e1_to_e8`, `E1`–`E8`).
- `POST /experiments` — Load saved results or execute a suite config (`use_saved_results`).
- `GET /experiments/{experiment_id}` / `GET /experiments/{experiment_id}/results`

## WebSocket Streaming (`backend/api/websocket/matches_ws.py`)
- `WS /ws/matches/{match_id}?after_seq=-1` streams JSON `MatchStreamMessage` payloads carrying `(match_id, tick, sequence_number)`. Clients ignore duplicate/stale sequences and send `{"action": "snapshot"}` to recover on gaps. Control frames: `poll`, `snapshot`, `step`, `pause`, `resume`, `stop`.

## PySide6 Desktop Studio (`visualization/desktop/`)
Launch with `python -m visualization.desktop` (or `football-desktop`). Supports `--api-url`, `--data-dir`, `--results-dir`, and `--headless-smoke`.
