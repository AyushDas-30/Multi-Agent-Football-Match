"""Catalog REST routes: clubs, players, seasons, and competitions (§17.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas.api_models import (
    CompetitionSummary,
    GlobalPlayerSearchResponse,
    PlayerDetailResponse,
    PlayerSeasonSummary,
    PlayerSummary,
    SeasonSummary,
    SquadEligibilityResponse,
    TeamSummary,
)
from backend.services.catalog_service import CatalogService
from player_model.ingestion.sync import SnapshotSyncStatus

router = APIRouter(tags=["catalog"])


def _catalog(request: Request) -> CatalogService:
    return request.app.state.catalog


@router.get("/competitions", response_model=list[CompetitionSummary])
def list_competitions(request: Request) -> list[CompetitionSummary]:
    return list(_catalog(request).list_competitions())


@router.get("/seasons", response_model=list[SeasonSummary])
def list_seasons(request: Request, competition: str | None = None) -> list[SeasonSummary]:
    return list(_catalog(request).list_seasons(competition=competition))


@router.get("/teams", response_model=list[TeamSummary])
def list_teams(
    request: Request,
    competition: str | None = None,
    season: str | None = None,
) -> list[TeamSummary]:
    return list(_catalog(request).list_teams(competition=competition, season=season))


@router.get("/teams/{team_id}/players", response_model=list[PlayerSummary])
def list_team_players(
    request: Request,
    team_id: str,
    competition: str | None = None,
    season: str | None = None,
    position: str | None = None,
    search: str | None = None,
) -> list[PlayerSummary]:
    players = list(
        _catalog(request).list_team_players(
            team_id,
            competition=competition,
            season=season,
            position=position,
            search=search,
        )
    )
    if not players and not _catalog(request).list_teams():
        raise HTTPException(status_code=404, detail=f"Team {team_id!r} not found.")
    return players


@router.get("/players/search", response_model=GlobalPlayerSearchResponse)
def search_players(
    request: Request,
    q: str = "",
    position: str | None = None,
    limit: int = 50,
    include_baseline: bool = True,
    offline: bool = False,
) -> GlobalPlayerSearchResponse:
    return _catalog(request).search_players(
        q,
        position=position,
        limit=limit,
        include_baseline=include_baseline,
        offline=offline,
    )


@router.get("/players/{player_id}", response_model=PlayerDetailResponse)
def get_player_detail(
    request: Request,
    player_id: str,
    team_id: str | None = None,
    competition: str | None = None,
    season: str | None = None,
    provider: str | None = None,
    on_date: str | None = None,
    offline: bool = False,
) -> PlayerDetailResponse:
    detail = _catalog(request).load_player_profile_on_demand(
        player_id,
        team_id=team_id,
        competition=competition,
        season=season,
        provider=provider,
        on_date=on_date,
        offline=offline,
    )
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Player {player_id!r} not found.")
    return detail


@router.get("/players/{player_id}/seasons", response_model=list[PlayerSeasonSummary])
def get_player_seasons(
    request: Request,
    player_id: str,
    provider: str | None = None,
    competition: str | None = None,
    season: str | None = None,
) -> list[PlayerSeasonSummary]:
    seasons = list(
        _catalog(request).get_player_seasons(
            player_id,
            provider=provider,
            competition=competition,
            season=season,
        )
    )
    if not seasons:
        raise HTTPException(status_code=404, detail=f"Player {player_id!r} not found.")
    return seasons


@router.get("/teams/{team_id}/eligibility", response_model=SquadEligibilityResponse)
def get_team_eligibility(
    request: Request,
    team_id: str,
    competition: str,
    season: str,
    on_date: str,
) -> SquadEligibilityResponse:
    return _catalog(request).get_squad_eligibility(
        team_id,
        competition=competition,
        season=season,
        on_date=on_date,
    )


@router.get("/sync/status", response_model=list[SnapshotSyncStatus])
def list_sync_statuses(request: Request) -> list[SnapshotSyncStatus]:
    return list(_catalog(request).list_sync_statuses())


@router.get("/sync/status/{source_key}", response_model=SnapshotSyncStatus)
def get_sync_status(request: Request, source_key: str) -> SnapshotSyncStatus:
    status = _catalog(request).get_sync_status(source_key)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Sync status for {source_key!r} not found.")
    return status
