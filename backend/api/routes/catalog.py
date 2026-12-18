"""Catalog REST routes: clubs, players, seasons, and competitions (§17.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas.api_models import (
    CompetitionSummary,
    PlayerDetailResponse,
    PlayerSeasonSummary,
    PlayerSummary,
    SeasonSummary,
    TeamSummary,
)
from backend.services.catalog_service import CatalogService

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


@router.get("/players/{player_id}", response_model=PlayerDetailResponse)
def get_player_detail(request: Request, player_id: str) -> PlayerDetailResponse:
    detail = _catalog(request).get_player_detail(player_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Player {player_id!r} not found.")
    return detail


@router.get("/players/{player_id}/seasons", response_model=list[PlayerSeasonSummary])
def get_player_seasons(request: Request, player_id: str) -> list[PlayerSeasonSummary]:
    seasons = list(_catalog(request).get_player_seasons(player_id))
    if not seasons:
        raise HTTPException(status_code=404, detail=f"Player {player_id!r} not found.")
    return seasons
