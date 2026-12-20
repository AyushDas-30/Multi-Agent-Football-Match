"""Unit tests for Step 26 provider coverage probe, budget math, and CSV/JSON gap validator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from player_model.ingestion.provider_coverage import (
    ClubCoverageSample,
    estimate_five_league_requests,
    evaluate_provider_readiness,
    main,
    probe_api_football,
    probe_sportmonks,
    validate_supplemental_import,
)


def test_five_league_budget_estimates_all_providers() -> None:
    af = estimate_five_league_requests("api_football")
    assert (af.leagues, af.clubs, af.fixtures_per_season) == (5, 96, 1752)
    assert af.backfill_requests == 7220
    assert af.monthly_steady_state_requests == 1998
    assert af.daily_steady_state_avg == pytest.approx(66.6)

    sm = estimate_five_league_requests("sportmonks")
    assert sm.backfill_requests == 1929
    assert sm.monthly_steady_state_requests == 879

    fd = estimate_five_league_requests("football_data")
    assert fd.backfill_requests == 1858
    assert fd.monthly_steady_state_requests == 879

    for pid in ("sportradar", "stats_perform_opta"):
        est = estimate_five_league_requests(pid)
        assert est.monthly_steady_state_requests == 879

    with pytest.raises(ValueError):
        estimate_five_league_requests("unknown_provider")


def test_evaluate_provider_readiness_exit_gate() -> None:
    bayern = ClubCoverageSample(
        club_name="FC Bayern München",
        team_id="157",
        squad_count=26,
        fixtures_count=34,
        results_count=14,
        standings_present=True,
        missing_fields=("xg",),
    )
    leverkusen = ClubCoverageSample(
        club_name="Bayer 04 Leverkusen",
        team_id="168",
        squad_count=25,
        fixtures_count=34,
        results_count=14,
        standings_present=True,
        missing_fields=("xa",),
    )
    ready = evaluate_provider_readiness("api_football", (bayern, leverkusen), other_leagues_checked={"Premier League": 5})
    assert ready.status == "READY"
    assert ready.missing_attributes == ("xa", "xg")

    incomplete = evaluate_provider_readiness(
        "api_football", (bayern, leverkusen.model_copy(update={"standings_present": False}))
    )
    assert incomplete.status == "INCOMPLETE"


def test_probes_block_without_key_and_parse_mocked_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    monkeypatch.delenv("API_SPORTS_KEY", raising=False)
    monkeypatch.delenv("SPORTMONKS_API_TOKEN", raising=False)
    monkeypatch.delenv("SPORTMONKS_TOKEN", raising=False)
    assert probe_api_football(cache_root=tmp_path).status == "BLOCKED_NEEDS_API_KEY"
    assert probe_sportmonks(cache_root=tmp_path).status == "BLOCKED_NEEDS_API_KEY"

    def _af_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/teams":
            return httpx.Response(200, json={"response": [{"team": {"id": 157, "name": "Bayern Munich"}}, {"team": {"id": 168, "name": "Bayer Leverkusen"}}]})
        if path == "/standings":
            return httpx.Response(200, json={"response": [{"league": {"id": 78}}]})
        if path == "/fixtures":
            lid = request.url.params.get("league")
            if lid == "78":
                return httpx.Response(
                    200,
                    json={
                        "response": [
                            {"fixture": {"status": {"short": "FT"}}, "teams": {"home": {"id": 157}, "away": {"id": 168}}},
                            {"fixture": {"status": {"short": "NS"}}, "teams": {"home": {"id": 168}, "away": {"id": 157}}},
                        ]
                    },
                )
            return httpx.Response(200, json={"response": [{"fixture": {"id": 1}}]})
        if path == "/players/squads":
            return httpx.Response(200, json={"response": [{"players": [{"id": i} for i in range(18)]}]})
        return httpx.Response(404)

    af_rep = probe_api_football(
        api_key="dummy_test_key",
        cache_root=tmp_path / "af",
        transport=httpx.MockTransport(_af_handler),
    )
    assert af_rep.status == "READY"
    assert len(af_rep.other_leagues_checked) == 4
    assert (tmp_path / "af" / "api_football").exists()

    def _sm_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/v3/football/standings/live/leagues/"):
            return httpx.Response(200, json={"data": [{"position": 1}]})
        if path.startswith("/v3/football/squads/teams/"):
            return httpx.Response(200, json={"data": [{"id": i} for i in range(20)]})
        if path.startswith("/v3/football/teams/"):
            return httpx.Response(200, json={"data": {"upcoming": [{"id": 2}], "latest": [{"id": 1}]}})
        return httpx.Response(404)

    sm_rep = probe_sportmonks(
        api_token="dummy_test_token",
        cache_root=tmp_path / "sm",
        transport=httpx.MockTransport(_sm_handler),
    )
    assert sm_rep.status == "READY"
    assert len(sm_rep.other_leagues_checked) == 4
    assert (tmp_path / "sm" / "sportmonks").exists()


def test_validate_supplemental_csv_json_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv_path = tmp_path / "gaps.csv"
    csv_path.write_text("player_id,team_id,season,xg,height_cm\n101,157,2026/27,0.42,\n", encoding="utf-8")
    ok, errs, nulls = validate_supplemental_import(csv_path)
    assert ok is True and errs == [] and nulls == ["height_cm"]

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps([{"player_id": "", "team_id": "157"}]), encoding="utf-8")
    ok2, errs2, _ = validate_supplemental_import(bad_json)
    assert ok2 is False and len(errs2) >= 2

    rc = main(["--budget-only"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed["five_league_budgets"]) == 5


def test_dotenv_loader_respects_existing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from player_model.ingestion.provider_coverage import _load_dotenv_if_present

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "API_FOOTBALL_KEY='from_file_key'\n"
        "SPORTMONKS_API_TOKEN=from_file_token\n"
        "EMPTY_KEY=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("API_FOOTBALL_KEY", "already_set")
    monkeypatch.delenv("SPORTMONKS_API_TOKEN", raising=False)
    monkeypatch.delenv("EMPTY_KEY", raising=False)

    _load_dotenv_if_present(env_file)

    assert os.environ["API_FOOTBALL_KEY"] == "already_set"
    assert os.environ["SPORTMONKS_API_TOKEN"] == "from_file_token"
    assert "EMPTY_KEY" not in os.environ
