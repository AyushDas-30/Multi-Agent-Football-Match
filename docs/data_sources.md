# Data Source and License Register (§6.2, §22.7, §24.4, Step 26)

This register tracks active and candidate external football datasets evaluated against the eight compliance criteria in Section 6.2 of [guide.md.md](../guide.md.md) and **Step 26** of [error_to_fix.md](../error_to_fix.md). Licensed or bulk datasets stored locally under `data/raw/` and `data/processed/` are gitignored and never committed to source control.

**Verification date (UTC/IST)**: `2026-12-19` (mid-season `2026/27`).

---

## 1. Active Retained Source (Historical Events): StatsBomb Open Data

- **Provider ID**: `statsbomb_open_data`
- **Source URL**: `https://github.com/statsbomb/open-data`
- **Role in v2.0**: Retained for **historical event-level streams** (`xG`, pass/shot coordinates, pressures, carries, 360 freeze-frames where available) and imitation/behavioural benchmarks.
- **Competition & season coverage**: 80 public competition-seasons (`competitions.json`), including `1. Bundesliga 2023/2024` (`competition_id=9`, `season_id=281`, 34 matches) and `FIFA World Cup 2022` (`competition_id=43`, `season_id=106`). **Does not cover current 2026/27 live fixtures/standings.**
- **Player & event coverage**: Starting XI + substitutes, positional stints, shirt numbers, cards, `Pass`, `Shot`, `Dribble`, `Carry`, `Pressure`, `Duel`, `Interception`, `Clearance`, `Block`, `Foul Committed`, `Goal Keeper`, `statsbomb_xg`. Unavailable fields (`xa`, `height_cm`) remain `null`.
- **Tracking data**: Event streams only (subset with event-level 360 freeze-frames; no continuous 22-player optical tracking).
- **Limits & caching**: Static JSON files via GitHub; cache immutably under `data/raw/` with SHA-256 checksum manifests (`manifest_<comp>_<season>.json`).
- **License & attribution**: StatsBomb Open Data Public License (`LICENSE.pdf`) for public research, education, and non-commercial analytics. Credit **StatsBomb** on derived outputs; no raw redistribution or commercial exploitation.

---

## 2. Step 26 Candidate Provider Comparison (Current Season: 2026/27)

### Target Benchmark Fixture & Leagues
- **Reference clubs (2026/27 Bundesliga, 2026-08-28 to 2027-05-22)**:
  - **FC Bayern München** (`API-Football team_id=157`, `Sportmonks team_id=503`)
  - **Bayer 04 Leverkusen** (`API-Football`: resolve dynamically via `/teams?league=78&season=2026`; `Sportmonks team_id=3321`)
  - **Target head-to-head fixtures (2026/27 Bundesliga)**: Matchday 16 (Bayern vs Leverkusen, **2027-01-13**, Allianz Arena) and Matchday 33 (Leverkusen vs Bayern, **2027-05-14 to 2027-05-16**, BayArena; exact kickoff TBC). *(Matchday 9 and Matchday 26 pair Bayern vs Mainz and Leverkusen vs Köln — verified `2026-12-19`.)*
- **All 5 target leagues (96 clubs, 1,752 fixtures/season)**:

| League | Clubs | Fixtures / Season | API-Football v3 ID | Sportmonks v3 ID | football-data.org Code |
|---|---:|---:|---:|---:|---|
| Premier League | 20 | 380 | `39` | `8` | `PL` |
| La Liga | 20 | 380 | `140` | `564` | `PD` |
| Serie A | 20 | 380 | `135` | `384` | `SA` |
| Ligue 1 | 18 | 306 | `61` | `301` | `FL1` |
| Bundesliga | 18 | 306 | `78` | `82` | `BL1` |

> **Live Sample Verification Gate (`2026-12-19`)**:
> - **Unauthenticated live check (`football-data.org` `/v4/competitions`, HTTP `200`)** — confirmed active `2026/27` coverage across all 5 target leagues:
>   - `PL` Premier League: `2026-08-21` to `2027-05-30` (`currentMatchday: 16`)
>   - `FL1` Ligue 1: `2026-08-22` to `2027-05-29` (`currentMatchday: 15`)
>   - `BL1` Bundesliga: `2026-08-28` to `2027-05-22` (`currentMatchday: 14`)
>   - `SA` Serie A: `2026-08-23` to `2027-05-30` (`currentMatchday: 16`)
>   - `PD` Primera Division: `2026-08-16` to `2027-05-30` (`currentMatchday: 23`)
> - **Authenticated 2-club live check (`API-Football` & `Sportmonks`)**: **BLOCKED_NEEDS_API_KEY** — no `.env` file or API keys (`API_FOOTBALL_KEY`, `SPORTMONKS_API_TOKEN`, `FOOTBALL_DATA_API_KEY`, `SPORTRADAR_API_KEY`) are configured in the local environment. Run the probe once keys are supplied:
> ```powershell
> python -m player_model.ingestion.provider_coverage --provider all --season-year 2026
> ```

---

### 2.1 Player Statistics & Coverage Matrix (Field-by-Field)

| Field / Capability | API-Football (v3) | Sportmonks (v3) | football-data.org (v4) | Sportradar Soccer | Stats Perform / Opta |
|---|---|---|---|---|---|
| **Fixtures, results, standings** | Yes (`/fixtures`, `/standings`) | Yes (`/fixtures`, `/standings/*`) | Yes (all tiers) | Yes (650–900+ comps) | Yes (`MA1`) |
| **Squads & lineups (formations, XI, bench)** | Yes (`/players/squads`, `/fixtures/lineups`) | Yes (`/squads/teams/{id}`, `lineups`) | Paid only (`Deep Data` EUR 29/mo+) | Yes | Yes (`MA1`) |
| **Match events (goals, cards, subs, VAR)** | Yes (`/fixtures/events`) | Yes (`events` include via `/core/types`) | Goals/cards/subs on `Deep Data`+ | Yes | Yes (`F24`, coordinate-tagged) |
| **Games / minutes / position / rating** | Yes (`games.*`) | Yes (`statistics.details` `type_id`s) | Appearances/basic profile (`Deep Data`+) | Yes | Yes |
| **Shots (`total`, `on target`)** | Yes (`shots.total`, `shots.on`) | Yes (`type_id` 42, 86, 41) | Team-level only (`+EUR 15/mo` add-on) | Yes | Yes |
| **Passes (`total`, `key`, `accuracy`)** | Yes (`passes.total`, `key`, `accuracy`) | Yes (`PASSES`, `ACCURATE_PASSES`, `KEY_PASSES`) | **Missing** | Yes | Yes (incl. coordinates) |
| **Progressive passes** | **Missing** (no pass coords) | **Missing** (no pass coords in base) | **Missing** | Extended tier (XY coords) | Yes (`F24` XY coords) |
| **Tackles / blocks / interceptions / clearances** | Tackles, blocks, interceptions (`tackles.*`); clearances **unverified/partial** | Yes (`TACKLES`, `INTERCEPTIONS`, `CLEARANCES`) | **Missing** | Yes (Extended) | Yes (`F24`) |
| **Dribbles (`attempts`, `success`, `past`)** | Yes (`dribbles.*`) | Yes (`DRIBBLE_ATTEMPTS`, `SUCCESSFUL_DRIBBLES`, `DRIBBLED_PAST`) | **Missing** | Yes (Extended) | Yes (`F24`) |
| **Duels & aerials** | `duels.total`, `duels.won` (aerial split limited) | Yes (`TOTAL_DUELS`, `DUELS_WON`, `AERIALS_WON`) | **Missing** | Yes (Extended) | Yes (`F24`) |
| **Fouls (`drawn`, `committed`) & cards** | Yes (`fouls.*`, `cards.yellow`/`yellowred`/`red`) | Yes (`PLAYER_FOULS_DRAWN`, `YELLOWCARDS`, `REDCARDS`) | Cards on `Deep Data`+; team fouls on add-on | Yes | Yes |
| **Penalties (`won`, `scored`, `missed`, `saved`)** | Yes (`penalty.*`) | Yes (via `type_id`) | Goal flag only | Yes | Yes |
| **xG / xA / xGoT / npxG** | **Missing** (not in standard v3 stats) | Optional **add-on** (`xG Basic` post-match, `xG Advanced` live; `xG`, `xGoT`, `xPTS`, `npxG`) | **Missing** | Higher/extended tiers | Yes (Opta xG / Analytics add-on) |
| **Injuries & transfers** | Yes (`/injuries`, `/transfers`) | Yes (`injuries`, `transfers` includes) | Limited / **missing** on Free | Extended tier | Commercial add-on |
| **Continuous optical tracking / GPS** | **Missing** | **Missing** | **Missing** | Event XY on Extended; optical separate | Separate (`Opta Vision`) |
| **Missing-field behavior** | Returns `null` on missing fields | May **omit** `type_id` entry rather than returning `0`/`null` | Endpoints locked on Free | Check Coverage Matrix endpoint | Feed-dependent |

---

### 2.2 Pricing, Rate Limits & Terms / Licensing Audit

| Provider | Published Plans & Pricing | Rate Limits | Caching | Model / ML Training | Publication / Redistribution of Derived Results |
|---|---|---|---|---|---|
| **API-Football (API-Sports)** | **Free**: `$0/mo` (100 req/day)<br>**Pro**: `~$19/mo` (7,500 req/day)<br>**Ultra**: `$26/mo` (75,000 req/day)<br>**Mega**: `$36/mo` (150,000 req/day)<br>*(excl. VAT; multi-month discounts available)* | Free: `10 req/min`<br>Pro: `300 req/min`<br>Ultra: `450 req/min`<br>Mega: `900 req/min`<br>Custom: up to `1,200 req/min`, `1.5M req/day`. Daily reset `00:00 UTC`; no surprise overages. | Standard app caching allowed; bulk permanent database hoarding violates fair use | Internal analytics/projections allowed; scraping/bulk harvesting for external commercial AI/LLM training requires **explicit Enterprise agreement** | Raw JSON/feed resale/redistribution **strictly prohibited**; app visualizations & unique analytical scores generally allowed for own product |
| **Sportmonks Football API** | **Free**: `EUR 0/mo` (limited leagues; no Big 5)<br>**Starter** *(5 leagues)*: `EUR 29/mo` (`EUR 24/mo` yearly)<br>**Growth** *(30 leagues)*: `EUR 99/mo` (`EUR 79/mo` yearly)<br>**Pro** *(120 leagues)*: `EUR 249/mo` (`EUR 199/mo` yearly)<br>**xG Basic add-on**: `+EUR 19-99/mo` *(post-match)*<br>**xG Advanced add-on**: `+EUR 199-399/mo` *(live)* | **Per-entity hourly limits**:<br>Free: `3,000/entity/hr`<br>Starter: `2,000/entity/hr`<br>Growth: `2,500/entity/hr`<br>Pro: `3,000/entity/hr`<br>Enterprise: `5,000/entity/hr` | **Explicitly encouraged** via official caching docs (TTL/Redis/CDN) within active subscription | **Gray area / unclear** in public self-serve ToS for commercial ML training — obtain **written confirmation / custom license** before publishing ML models trained on raw feeds | Raw data transfer/resale **strictly prohibited**; permitted only to power own app/website/game |
| **football-data.org** | **Free**: `EUR 0/mo` (12 comps)<br>**Livescores**: `EUR 12/mo`<br>**ML Pack Light**: `EUR 29/mo` (10 seasons trends)<br>**Free + Deep Data**: `EUR 29/mo` (lineups, squads, cards)<br>**Standard**: `EUR 49/mo` (30 comps)<br>**Advanced**: `EUR 99/mo` (50 comps)<br>**Pro**: `EUR 199/mo` (100 comps)<br>**Statistic Add-On**: `+EUR 15/mo` *(excl. VAT)* | Free: `10 calls/min`<br>Livescores / ML Light: `20 calls/min`<br>Deep Data: `30 calls/min`<br>Standard: `60 calls/min`<br>Advanced: `100 calls/min`<br>Pro: `120 calls/min` | Reasonable TTL caching allowed for latency & rate compliance; keep refreshed | Check current ToS before training/publishing; `ML Pack Light` explicitly targets trend/form analytics | Raw feed/bulk dataset redistribution **strictly prohibited** |
| **Sportradar Soccer API** | **Custom Enterprise Quote** (industry reports `~$1,000-$1,300+/mo`); **Trial Access** key via Developer Portal | Contract-specific (separate trial vs production keys) | Governed by B2B SLA contract | Contract-specific; confirm rights in enterprise agreement | Strictly contractual; no unauthorized redistribution |
| **Stats Perform / Opta** | **Custom Enterprise Quote** (sales-led; typically high hundreds to thousands USD/mo+ depending on feeds/leagues/latency) | Contract-specific | Strictly contractual | Strictly contractual; requires written AI/ML clearance | Heavily protected; attribution & commercial license required |

### 2.3 Update Cadence, Freshness & Verification Dates

| Provider | Live Score / Events Refresh | Player Stats & Post-Match Finalization | Standings Refresh | Data Verification / Update Date |
|---|---|---|---|---|
| **API-Football (v3)** | ~`15 seconds` (REST polling; no native webhooks) | Per-minute / periodic live batch; finalized shortly after `FT` | Dynamic after match updates | `2026-12-19` (docs/pricing; live probe blocked on key) |
| **Sportmonks (v3)** | ~`15 seconds` at server (`fixtures/latest` delta polling; no native webhooks) | Dynamic in-play; `xG Advanced` updates every `30–60s`; post-match adjustments settle after `FT` | Live recalculation as scores move to `FT` | `2026-12-19` (docs/pricing; live probe blocked on token) |
| **football-data.org (v4)** | **Delayed** on Free (`~5 min+`); real-time on `Livescores` (`EUR 12/mo`+) | Basic goals/cards on `Deep Data`+ post-match; no full per-player passing/defensive feeds | Updated after match results | `2026-12-19` (**HTTP `200` live verified** `/v4/competitions`) |
| **Sportradar Soccer** | Low-latency push/feed (`<4s` on top coverage tiers) | Real-time feeds + post-match QC | Real-time | `2026-12-19` (public docs only; trial/enterprise key needed) |
| **Stats Perform / Opta** | Near-instant analyst + AI (`Opta Vision`) live feeds | Real-time event stream (`F24`) + audited post-match `xG` | Real-time | `2026-12-19` (public docs only; enterprise contract needed) |
| **StatsBomb Open Data** | Static historical releases (no live feed) | Curated static JSON snapshots | Historical only | `2026-12-19` (retained for historical events) |

*Note: All commercial API terms above reflect publicly documented policies as of `2026-12-19` and do not constitute legal advice. Verify final clauses inside the provider dashboard before subscribing.*

---

## 3. Five-League Request Budget & Monthly Cost Estimate

Basis: **5 leagues, 96 clubs, 1,752 fixtures/season (~195 fixtures/month over a 9-month season)**. Verified via `python -m player_model.ingestion.provider_coverage --budget-only`.

| Provider | Initial Full-Season Backfill | Monthly Steady-State | Daily Steady-State Avg | Recommended Tier & Monthly Cost |
|---|---:|---:|---:|---|
| **API-Football v3** *(unbatched)* | `7,220` req *(5×4 league + 96×2 squad/transfer + 1,752×4 fixture detail)* | `1,998` req *(15×30 daily + 192×4 weekly + 195×4 detail)* | `66.6 req/day` | **Pro `$19/mo`** (backfill finishes in 1 day; steady-state fits easily with room for live checks). *Batched steady-state ≈ `1,413/mo` (`47.1/day`).* |
| **Sportmonks v3** *(batched includes)* | `1,929` req *(5×2 + 96 + 71 fixture pages + 1,752 include calls)* | `879` req *(10×30 daily + 96×4 weekly + 195 detail)* | `29.3 req/day` | **Starter `EUR 29/mo`** (`EUR 24/mo` yearly) for all 5 leagues; optional **xG Basic `+EUR 19-99/mo`** (confirm exact quote in dashboard). |
| **football-data.org v4** | `1,858` req *(5×2 + 96 + 1,752)* | `879` req | `29.3 req/day` | **Deep Data + Statistic Add-On `EUR 44/mo`** — lacks per-player passing, tackles, dribbles, duels, and xG. |
| **Sportradar Soccer API** | `~1,858` req (schema-dependent) | `~879` req | `~29.3 req/day` | Custom enterprise quote (`~$1,000-$1,300+/mo`) — overkill for initial v2.0 budget. |
| **Stats Perform / Opta** | `~1,858` req (feed-dependent) | `~879` req | `~29.3 req/day` | Custom enterprise quote — overkill unless commercial broadcast/pro licensing is secured. |

---

## 4. Preliminary Recommendation & Gap Strategy

1. **Best-Value Primary Candidate for Current-Season Profiles**: **API-Football Pro (`~$19/mo`)** covers **all 5 leagues**, squads, lineups, events, per-player stats (shots, passes, key passes, accuracy, tackles, blocks, interceptions, dribbles, duels, fouls, cards, penalties), injuries, and transfers at the lowest transparent monthly price.
   - *Known gaps*: No native `xG` / `xA`, no pass/shot XY coordinates (`progressive_passes`), and no optical tracking.
2. **Best-Richness Alternative (If xG & Cleaner Normalized `type_id` Metrics Justify Cost)**: **Sportmonks Starter (`EUR 29/mo`) + optional xG Basic add-on (`+EUR 19-99/mo`)** covers exactly 5 leagues, includes richer defensive/aerial splits (`CLEARANCES`, `AERIALS_WON`), explicitly encourages caching, and supplies post-match `xG`/`xGoT`/`npxG`/`xPTS` via add-on.
   - *Watch-out*: Verify Starter + xG Basic exact bundle quote and written ML-training permission before committing; handle omitted `type_id` values carefully as missing/zero per documentation.
3. **Not Recommended as Primary**: **football-data.org** (no per-player stats on Free, missing passing/tackling/dribbling/duels/xG even with paid add-ons), **Sportradar**, and **Stats Perform / Opta** (enterprise pricing out of proportion unless commercial funding is in place).
4. **Gap-Fill & Fallback Strategy**:
   - Retain **StatsBomb Open Data** for historical event streams, pass/shot coordinates, `statsbomb_xg`, and imitation/behavioural benchmarks.
   - Use our existing calibrated `LogisticXGModel` (`analytics/xg/model.py`) when shot context exists, or leave `xg`/`xa` as `null` when unavailable.
   - Support **supplemental CSV/JSON imports** validated by `validate_supplemental_import` in `player_model/ingestion/provider_coverage.py` (never fabricating missing attributes).

---

## 5. Other Noted Non-API Sources (Historical / Reference Only)

| Source | Category | Tracking | Notes / Restrictions |
|---|---|---|---|
| `FBref` | Season aggregates / per-90 tables | No | Underlying Opta data terms restrict automated scraping and redistribution |
| `Understat` | Match shots & xG / xA models | No | Verify robots/rate terms and non-commercial restrictions before automated access |

---

## 6. Step 26 Exit Gate Checklist

- [x] API-Football and Sportmonks compared side-by-side (fields, IDs, pricing, limits, licensing, gaps)
- [x] All 5 target leagues mapped (`Premier League`, `La Liga`, `Bundesliga`, `Serie A`, `Ligue 1`)
- [x] `football-data.org`, `Sportradar`, and `Stats Perform / Opta` documented
- [x] Caching, ML/model training, and publication/redistribution terms checked
- [x] Provider update cadence, freshness, and verification dates recorded
- [x] Five-league request volume and monthly cost estimated
- [x] StatsBomb retained; CSV/JSON gap-import validator implemented (`player_model/ingestion/provider_coverage.py`)
- [ ] **Live authenticated 2-club 2026/27 Bundesliga probe** (`Bayern Munich` & `Bayer Leverkusen`: squads, fixtures, results, standings) — **deferred by user (`2026-12-19`)** until `API_FOOTBALL_KEY` or `SPORTMONKS_API_TOKEN` is placed in `.env` (mocked probe & `.env` loader verified; unauthenticated checks returned `403`/`401`). Run `python -m player_model.ingestion.provider_coverage --provider all --season-year 2026` once keys are supplied.
