"""Step 64: Validate installed football libraries, live retrievals, access status, and caching."""

from __future__ import annotations

import json
from pathlib import Path
import time

import requests

from player_model.ingestion.library_adapters import probe_installed_libraries


def _probe_statsbombpy() -> dict[str, object]:
    from statsbombpy import sb

    t0 = time.perf_counter()
    comps = sb.competitions()
    top5 = comps[
        comps["competition_name"].str.contains(
            "Bundesliga|Premier League|La Liga|Serie A|Ligue 1", case=False, na=False
        )
    ]
    matches = sb.matches(competition_id=9, season_id=281)
    lineups = sb.lineups(match_id=3895292)
    return {
        "ok": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "competition_seasons": len(comps),
        "top5_entries": len(top5),
        "bundesliga_23_24_matches": len(matches),
        "sample_match_3895292_teams": sorted(lineups.keys()),
        "license": "StatsBomb Open Data Public License (non-commercial research/education; attribution required)",
    }


def _probe_kloppy_metrica() -> dict[str, object]:
    from kloppy import metrica

    t0 = time.perf_counter()
    ds = metrica.load_open_data(match_id=1, limit=25)
    f0 = ds.records[0]
    return {
        "ok": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frames_loaded": len(ds.records),
        "frame_rate_hz": ds.metadata.frame_rate,
        "teams": [t.name for t in ds.metadata.teams],
        "sample_player_count": len(f0.players_coordinates),
        "license": "Metrica Sports Open Tracking Sample Data (public research sample)",
    }


def _probe_understat_league(session: requests.Session, league: str, season: str) -> dict[str, object]:
    url = f"https://understat.com/getLeagueData/{league}/{season}"
    headers = {"X-Requested-With": "XMLHttpRequest", "Referer": f"https://understat.com/league/{league}/{season}"}
    try:
        r = session.get(url, headers=headers, timeout=15)
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code, "league": league, "season": season}
        payload = r.json()
        players = payload.get("players", [])
        return {
            "ok": bool(players),
            "status": r.status_code,
            "league": league,
            "season": season,
            "player_count": len(players),
            "sample_keys": sorted(players[0].keys()) if players else [],
            "sample_player": players[0] if players else None,
        }
    except Exception as exc:
        return {"ok": False, "league": league, "season": season, "error": f"{type(exc).__name__}: {exc}"}


def _probe_http_access(session: requests.Session, name: str, url: str) -> dict[str, object]:
    try:
        r = session.get(url, timeout=10)
        cf_gate = "cf-mitigated" in {k.lower() for k in r.headers}
        return {"name": name, "status": r.status_code, "cloudflare_gate": cf_gate, "accessible": r.status_code == 200 and not cf_gate}
    except Exception as exc:
        return {"name": name, "accessible": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    libs = [s.model_dump(mode="json") for s in probe_installed_libraries()]
    session = requests.Session()
    session.headers.update({"User-Agent": "football-agents-research/0.1"})

    understat_probes = [
        _probe_understat_league(session, league, "2026")
        for league in ("EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1")
    ]
    if not any(p.get("ok") for p in understat_probes):
        understat_probes.append(_probe_understat_league(session, "EPL", "2025"))

    report = {
        "installed_libraries": libs,
        "statsbombpy": _probe_statsbombpy(),
        "kloppy_metrica": _probe_kloppy_metrica(),
        "understat_api_probes": understat_probes,
        "other_source_access": [
            _probe_http_access(session, "FBref", "https://fbref.com/en/comps/9/stats/Premier-League-Stats"),
            _probe_http_access(session, "SoFIFA", "https://sofifa.com/players"),
        ],
        "dependency_conflicts": {
            "socceraction_1_5_3": "Requires Python <3.13,>=3.9 and numpy<2.0, lxml<5.0 (incompatible with Python 3.13.5 / numpy 2.3.2)",
            "databallpy_0_8_1": "Requires numpy<2.3.0 and pyarrow<23.0 on Python 3.13 (conflicts with numpy 2.3.2)",
            "soccerdata_2026_43_0": "Pulls seleniumbase (anti-bot browser automation) and downgrades pytest 9.2.0 -> 9.1.1",
        },
    }
    out = Path("experiments/results/step64_library_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
