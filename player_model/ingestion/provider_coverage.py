"""Step 26 provider coverage probe, 5-league request estimator, and gap-import validator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

TARGET_FIVE_LEAGUES: dict[str, tuple[int, int]] = {
    "Premier League": (20, 380),
    "La Liga": (20, 380),
    "Serie A": (20, 380),
    "Ligue 1": (18, 306),
    "Bundesliga": (18, 306),
}

API_FOOTBALL_LEAGUE_IDS: dict[str, int] = {
    "Premier League": 39,
    "La Liga": 140,
    "Bundesliga": 78,
    "Serie A": 135,
    "Ligue 1": 61,
}

SPORTMONKS_LEAGUE_IDS: dict[str, int] = {
    "Premier League": 8,
    "Bundesliga": 82,
    "La Liga": 564,
    "Serie A": 384,
    "Ligue 1": 301,
}

FOOTBALL_DATA_LEAGUE_CODES: dict[str, str] = {
    "Premier League": "PL",
    "La Liga": "PD",
    "Bundesliga": "BL1",
    "Serie A": "SA",
    "Ligue 1": "FL1",
}

ReadinessStatus = Literal["READY", "INCOMPLETE", "BLOCKED_NEEDS_API_KEY"]

_REQUIRED_GAP_FIELDS = ("player_id", "team_id", "season")
_API_TIMEOUT_SECONDS = 20.0


class FiveLeagueBudgetEstimate(BaseModel):
    """Estimated HTTP request volume and published monthly plan cost across 5 target leagues."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str = Field(min_length=1)
    leagues: int = Field(ge=1)
    clubs: int = Field(ge=1)
    fixtures_per_season: int = Field(ge=1)
    season_months: int = Field(default=9, ge=1)
    backfill_requests: int = Field(ge=0)
    monthly_steady_state_requests: int = Field(ge=0)
    daily_steady_state_avg: float = Field(ge=0.0)
    published_plan_name: str = Field(min_length=1)
    monthly_cost_label: str = Field(min_length=1)
    notes: str = ""


class ClubCoverageSample(BaseModel):
    """Verified coverage snapshot for one club within a target competition-season."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    club_name: str = Field(min_length=1)
    team_id: str | None = None
    squad_count: int = Field(default=0, ge=0)
    fixtures_count: int = Field(default=0, ge=0)
    results_count: int = Field(default=0, ge=0)
    standings_present: bool = False
    missing_fields: tuple[str, ...] = ()

    @property
    def is_usable(self) -> bool:
        return (
            self.squad_count >= 11
            and self.fixtures_count >= 1
            and self.results_count >= 1
            and self.standings_present
        )


class ProviderReadinessReport(BaseModel):
    """Step 26 readiness assessment across two Bundesliga clubs and remaining target leagues."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str = Field(min_length=1)
    checked_at_utc: str = Field(min_length=1)
    competition: str = "Bundesliga"
    season: str = "2026/27"
    status: ReadinessStatus
    clubs: tuple[ClubCoverageSample, ...] = ()
    other_leagues_checked: dict[str, int] = Field(default_factory=dict)
    missing_attributes: tuple[str, ...] = ()
    blocked_reason: str | None = None


def estimate_five_league_requests(provider_id: str, season_months: int = 9) -> FiveLeagueBudgetEstimate:
    """Compute transparent 5-league backfill and monthly steady-state request estimates."""
    n_leagues = len(TARGET_FIVE_LEAGUES)
    n_clubs = sum(clubs for clubs, _ in TARGET_FIVE_LEAGUES.values())
    n_fixtures = sum(fixtures for _, fixtures in TARGET_FIVE_LEAGUES.values())
    monthly_fixtures = round(n_fixtures / season_months)

    if provider_id == "api_football":
        backfill = n_leagues * 4 + n_clubs * 2 + n_fixtures * 4
        monthly = n_leagues * 3 * 30 + n_clubs * 2 * 4 + monthly_fixtures * 4
        plan, cost = "Pro (7,500 req/day, 300 req/min)", "$19/month (excl. VAT)"
        notes = "Unbatched estimate (players, lineups, events, statistics separate). No native xG/xA."
    elif provider_id == "sportmonks":
        backfill = n_leagues * 2 + n_clubs + (n_fixtures // 25 + 1) + n_fixtures
        monthly = n_leagues * 2 * 30 + n_clubs * 4 + monthly_fixtures
        plan, cost = "Starter (5 leagues, 2,000 req/entity/hour)", "EUR 29/mo (EUR 24/mo yearly); xG Basic +EUR 19-99/mo"
        notes = "Uses include batching. Confirm Starter xG add-on price in dashboard before subscribing."
    elif provider_id == "football_data":
        backfill = n_leagues * 2 + n_clubs + n_fixtures
        monthly = n_leagues * 2 * 30 + n_clubs * 4 + monthly_fixtures
        plan, cost = "Free + Deep Data (+ optional Statistic Add-On)", "EUR 29/mo (+EUR 15/mo = EUR 44/mo excl. VAT)"
        notes = "Free EUR 0/mo lacks lineups/cards/player stats; even add-on lacks per-player passing/tackles/xG."
    elif provider_id == "sportradar":
        backfill = n_leagues * 2 + n_clubs + n_fixtures
        monthly = n_leagues * 2 * 30 + n_clubs * 4 + monthly_fixtures
        plan, cost = "Custom Enterprise Quote", "Custom (industry reports ~$1,000-$1,300+/mo)"
        notes = "Trial portal key available for evaluation; includes XY event coordinates on extended tier."
    elif provider_id == "stats_perform_opta":
        backfill = n_leagues * 2 + n_clubs + n_fixtures
        monthly = n_leagues * 2 * 30 + n_clubs * 4 + monthly_fixtures
        plan, cost = "Custom Enterprise Quote", "Custom (high hundreds to thousands USD/mo+)"
        notes = "Sales-led MA1/F24/xG commercial licensing; no public self-serve pricing."
    else:
        raise ValueError(f"Unknown provider_id: {provider_id!r}")

    return FiveLeagueBudgetEstimate(
        provider_id=provider_id,
        leagues=n_leagues,
        clubs=n_clubs,
        fixtures_per_season=n_fixtures,
        season_months=season_months,
        backfill_requests=backfill,
        monthly_steady_state_requests=monthly,
        daily_steady_state_avg=round(monthly / 30.0, 1),
        published_plan_name=plan,
        monthly_cost_label=cost,
        notes=notes,
    )


def evaluate_provider_readiness(
    provider_id: str,
    clubs: Sequence[ClubCoverageSample],
    *,
    competition: str = "Bundesliga",
    season: str = "2026/27",
    other_leagues_checked: dict[str, int] | None = None,
    missing_attributes: Sequence[str] = (),
) -> ProviderReadinessReport:
    """Apply Step 26 exit gate: >= 2 usable clubs with squads, fixtures, results, and standings."""
    usable_count = sum(1 for club in clubs if club.is_usable)
    status: ReadinessStatus = "READY" if usable_count >= 2 else "INCOMPLETE"
    combined_missing = sorted(
        set(missing_attributes) | {f for club in clubs for f in club.missing_fields}
    )
    return ProviderReadinessReport(
        provider_id=provider_id,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        competition=competition,
        season=season,
        status=status,
        clubs=tuple(clubs),
        other_leagues_checked=dict(other_leagues_checked or {}),
        missing_attributes=tuple(combined_missing),
    )


def _save_probe_json(provider_id: str, filename: str, payload: Any, cache_root: Path) -> None:
    target_dir = cache_root / provider_id / date.today().isoformat()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    if not path.exists():
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _blocked_report(provider_id: str, env_var: str, season: str) -> ProviderReadinessReport:
    return ProviderReadinessReport(
        provider_id=provider_id,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        season=season,
        status="BLOCKED_NEEDS_API_KEY",
        blocked_reason=f"Environment variable {env_var} is not set; live API probe skipped.",
    )


def probe_api_football(
    api_key: str | None = None,
    *,
    season_year: int = 2026,
    cache_root: Path = Path("data/raw/probes"),
    transport: httpx.BaseTransport | None = None,
) -> ProviderReadinessReport:
    """Run a minimal authenticated API-Football v3 probe for two 2026/27 Bundesliga clubs."""
    key = api_key or os.environ.get("API_FOOTBALL_KEY") or os.environ.get("API_SPORTS_KEY")
    if not key:
        return _blocked_report("api_football", "API_FOOTBALL_KEY", f"{season_year}/{str(season_year + 1)[-2:]}")

    headers = {"x-apisports-key": key}
    base = "https://v3.football.api-sports.io"
    with httpx.Client(base_url=base, headers=headers, timeout=_API_TIMEOUT_SECONDS, transport=transport) as client:
        teams_payload = client.get("/teams", params={"league": 78, "season": season_year}).json()
        _save_probe_json("api_football", "bundesliga_teams.json", teams_payload, cache_root)
        standings_payload = client.get("/standings", params={"league": 78, "season": season_year}).json()
        _save_probe_json("api_football", "bundesliga_standings.json", standings_payload, cache_root)
        fixtures_payload = client.get("/fixtures", params={"league": 78, "season": season_year}).json()
        _save_probe_json("api_football", "bundesliga_fixtures.json", fixtures_payload, cache_root)

        clubs: list[ClubCoverageSample] = []
        team_entries = teams_payload.get("response", [])
        target_names = ("bayern", "leverkusen")
        selected = [
            entry["team"]
            for entry in team_entries
            if any(tok in str(entry.get("team", {}).get("name", "")).lower() for tok in target_names)
        ][:2]
        if len(selected) < 2:
            selected = [entry["team"] for entry in team_entries[:2]]

        all_fixtures = fixtures_payload.get("response", [])
        has_standings = bool(standings_payload.get("response"))
        for team in selected:
            tid = team["id"]
            squad_payload = client.get("/players/squads", params={"team": tid}).json()
            _save_probe_json("api_football", f"squad_{tid}.json", squad_payload, cache_root)
            players = squad_payload.get("response", [{}])[0].get("players", []) if squad_payload.get("response") else []
            team_fix = [
                f for f in all_fixtures
                if f.get("teams", {}).get("home", {}).get("id") == tid
                or f.get("teams", {}).get("away", {}).get("id") == tid
            ]
            results = [f for f in team_fix if f.get("fixture", {}).get("status", {}).get("short") in {"FT", "AET", "PEN"}]
            clubs.append(
                ClubCoverageSample(
                    club_name=str(team.get("name", tid)),
                    team_id=str(tid),
                    squad_count=len(players),
                    fixtures_count=len(team_fix),
                    results_count=len(results),
                    standings_present=has_standings,
                    missing_fields=("xg", "xa"),
                )
            )

        other_counts: dict[str, int] = {}
        for league_name, lid in API_FOOTBALL_LEAGUE_IDS.items():
            if league_name == "Bundesliga":
                continue
            sample = client.get("/fixtures", params={"league": lid, "season": season_year, "next": 5}).json()
            other_counts[league_name] = len(sample.get("response", []))

    return evaluate_provider_readiness(
        "api_football",
        clubs,
        season=f"{season_year}/{str(season_year + 1)[-2:]}",
        other_leagues_checked=other_counts,
        missing_attributes=("xg", "xa", "optical_tracking", "progressive_passes"),
    )


def probe_sportmonks(
    api_token: str | None = None,
    *,
    cache_root: Path = Path("data/raw/probes"),
    transport: httpx.BaseTransport | None = None,
) -> ProviderReadinessReport:
    """Run a minimal authenticated Sportmonks v3 probe for Bayern (503) and Leverkusen (3321)."""
    token = api_token or os.environ.get("SPORTMONKS_API_TOKEN") or os.environ.get("SPORTMONKS_TOKEN")
    if not token:
        return _blocked_report("sportmonks", "SPORTMONKS_API_TOKEN", "2026/27")

    base = "https://api.sportmonks.com/v3/football"
    params = {"api_token": token}
    with httpx.Client(base_url=base, timeout=_API_TIMEOUT_SECONDS, transport=transport) as client:
        standings = client.get("/standings/live/leagues/82", params=params).json()
        _save_probe_json("sportmonks", "bundesliga_standings.json", standings, cache_root)
        has_standings = bool(standings.get("data"))

        clubs: list[ClubCoverageSample] = []
        for club_name, tid in (("FC Bayern München", 503), ("Bayer 04 Leverkusen", 3321)):
            squad = client.get(f"/squads/teams/{tid}", params=params).json()
            _save_probe_json("sportmonks", f"squad_{tid}.json", squad, cache_root)
            team_fix = client.get(f"/teams/{tid}", params={**params, "include": "upcoming;latest"}).json()
            _save_probe_json("sportmonks", f"team_{tid}_fixtures.json", team_fix, cache_root)
            data_obj = team_fix.get("data", {})
            upcoming = data_obj.get("upcoming", []) or []
            latest = data_obj.get("latest", []) or []
            clubs.append(
                ClubCoverageSample(
                    club_name=club_name,
                    team_id=str(tid),
                    squad_count=len(squad.get("data", []) or []),
                    fixtures_count=len(upcoming) + len(latest),
                    results_count=len(latest),
                    standings_present=has_standings,
                    missing_fields=("optical_tracking", "gps_sprints"),
                )
            )

        other_counts: dict[str, int] = {}
        for league_name, lid in SPORTMONKS_LEAGUE_IDS.items():
            if league_name == "Bundesliga":
                continue
            sample = client.get(f"/standings/live/leagues/{lid}", params=params).json()
            other_counts[league_name] = len(sample.get("data", []) or [])

    return evaluate_provider_readiness(
        "sportmonks",
        clubs,
        season="2026/27",
        other_leagues_checked=other_counts,
        missing_attributes=("optical_tracking", "gps_sprints", "xg_requires_addon"),
    )


def validate_supplemental_import(path: str | Path) -> tuple[bool, list[str], list[str]]:
    """Validate a CSV or JSON gap-fill import file without fabricating missing fields."""
    source = Path(path)
    if not source.exists():
        return False, [f"File not found: {source}"], []

    rows: list[dict[str, Any]]
    suffix = source.suffix.lower()
    if suffix == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("records", [])
    else:
        return False, [f"Unsupported extension {suffix!r}; expected .csv or .json."], []

    if not rows:
        return False, ["Supplemental import contains zero records."], []

    errors: list[str] = []
    null_fields: set[str] = set()
    first_keys = set(rows[0].keys())
    for req in _REQUIRED_GAP_FIELDS:
        if req not in first_keys:
            errors.append(f"Missing required column: {req!r}")
    for idx, row in enumerate(rows):
        for req in _REQUIRED_GAP_FIELDS:
            if req in row and (row[req] is None or str(row[req]).strip() == ""):
                errors.append(f"Row {idx} has empty required field {req!r}")
        for key, val in row.items():
            if val is None or str(val).strip() == "":
                null_fields.add(key)
    return len(errors) == 0, errors, sorted(null_fields)


def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE entries from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_value = value.strip().strip('"').strip("'")
        if clean_key and clean_value:
            os.environ.setdefault(clean_key, clean_value)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Step 26 provider coverage & budget CLI.")
    parser.add_argument(
        "--provider",
        choices=("api_football", "sportmonks", "all"),
        default="all",
    )
    parser.add_argument("--budget-only", action="store_true")
    parser.add_argument("--season-year", type=int, default=2026)
    args = parser.parse_args(argv)

    budgets = [
        estimate_five_league_requests(pid).model_dump()
        for pid in ("api_football", "sportmonks", "football_data", "sportradar", "stats_perform_opta")
    ]
    output: dict[str, Any] = {"five_league_budgets": budgets}
    if not args.budget_only:
        reports: list[dict[str, Any]] = []
        if args.provider in {"api_football", "all"}:
            reports.append(probe_api_football(season_year=args.season_year).model_dump())
        if args.provider in {"sportmonks", "all"}:
            reports.append(probe_sportmonks().model_dump())
        output["live_probes"] = reports
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
