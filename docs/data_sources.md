# Data Source and License Register (§6.2, §22.7, §24.4)

This register tracks candidate and active external football datasets evaluated against the eight compliance criteria in Section 6.2 of [guide.md.md](../guide.md.md). Licensed or bulk datasets stored locally under `data/raw/` and `data/processed/` are gitignored and never committed to source control.

## Active Primary Source: StatsBomb Open Data

- **Provider ID**: `statsbomb_open_data`
- **Source URL**: `https://github.com/statsbomb/open-data`
- **1. Competition & season coverage**: 80 public competition-seasons (`competitions.json`), including `1. Bundesliga 2023/2024` (`competition_id=9`, `season_id=281`, 34 matches) and `FIFA World Cup 2022` (`competition_id=43`, `season_id=106`).
- **2. Player & event coverage**: Complete match-level lineups (starting XI + substitutes, positional stints, shirt numbers, cards) and full event streams (`Pass`, `Shot`, `Dribble`, `Carry`, `Pressure`, `Duel`, `Interception`, `Clearance`, `Block`, `Foul Committed`, `Goal Keeper`, `statsbomb_xg`). Unavailable fields (`xa`, `height_cm`) are preserved as `null` rather than fabricated.
- **3. Tracking data availability**: Event-stream dataset only; full 22-player continuous optical tracking is unavailable (subset of competitions include event-level 360 freeze-frames).
- **4. API / download limits**: Served as static JSON files on GitHub (`raw.githubusercontent.com`); fetch minimally and cache immutably under `data/raw/`.
- **5. Attribution requirements**: Must credit **StatsBomb** as data source (and follow StatsBomb logo/media requirements when publishing derived outputs).
- **6. License & permitted use**: Permitted for public research, education, and non-commercial analytics under the StatsBomb Open Data Public License (`LICENSE.pdf` in upstream repository).
- **7. Commercial use & redistribution**: Commercial exploitation and raw dataset redistribution are restricted under StatsBomb terms; only local derived analytics/profiles may be generated, and raw data stays out of git.
- **8. Automated access**: Direct HTTP download of published JSON assets allowed for local caching; avoid repeated bulk polling by writing immutable files once with SHA-256 checksum manifests (`manifest_<comp>_<season>.json`).

## Evaluated Candidate Sources (Future Multi-Provider Adapters)

| Source | Category | Tracking | Notes / Restrictions |
|---|---|---|---|
| `football-data.org` | Competitions, fixtures, lineups | No | Free tier rate-limited; commercial license required for paid tiers |
| `FBref` | Season aggregates / per-90 tables | No | Underlying Opta data terms restrict automated scraping/redistribution |
| `Understat` | Match shots & xG / xA models | No | Verify robots/rate terms and non-commercial restrictions before automated access |
