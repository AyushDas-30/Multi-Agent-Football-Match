"""Match lifecycle, control, event, statistics, and replay REST routes (§17.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.api.schemas.api_models import (
    ManualSubstitutionRequest,
    ManualSubstitutionResponse,
    MatchCreateRequest,
    MatchPreviewRequest,
    MatchPreviewResponse,
    MatchStateResponse,
    MatchStatisticsResponse,
    MatchStepRequest,
    MatchStreamMessage,
    MatchTacticsUpdateRequest,
)
from backend.services.match_manager import MatchSessionManager
from simulation.events.schemas import MatchEvent
from simulation.replay.schemas import MatchReplay

router = APIRouter(tags=["matches"])


def _manager(request: Request) -> MatchSessionManager:
    return request.app.state.matches


def _lookup_or_404(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/matches/preview", response_model=MatchPreviewResponse)
def preview_match(request: Request, body: MatchPreviewRequest) -> MatchPreviewResponse:
    return _manager(request).preview_match(body)


@router.post("/matches", response_model=MatchStateResponse)
def create_match(request: Request, body: MatchCreateRequest) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).create_match, body)


@router.get("/matches", response_model=list[MatchStateResponse])
def list_matches(request: Request) -> list[MatchStateResponse]:
    return list(_manager(request).list_matches())


@router.get("/matches/{match_id}", response_model=MatchStateResponse)
def get_match(request: Request, match_id: str) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).get_match_state, match_id)


@router.post("/matches/{match_id}/pause", response_model=MatchStateResponse)
def pause_match(request: Request, match_id: str) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).pause_match, match_id)


@router.post("/matches/{match_id}/resume", response_model=MatchStateResponse)
def resume_match(request: Request, match_id: str) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).resume_match, match_id)


@router.post("/matches/{match_id}/stop", response_model=MatchStateResponse)
def stop_match(request: Request, match_id: str) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).stop_match, match_id)


@router.post("/matches/{match_id}/step", response_model=MatchStateResponse)
def step_match(request: Request, match_id: str, body: MatchStepRequest | None = None) -> MatchStateResponse:
    ticks = body.ticks if body is not None else 1
    return _lookup_or_404(_manager(request).step_match, match_id, ticks=ticks, client_initiated=True)


@router.post("/matches/{match_id}/speed", response_model=MatchStateResponse)
def set_match_speed(
    request: Request, match_id: str, speed: float = Query(..., gt=0.0)
) -> MatchStateResponse:
    return _lookup_or_404(_manager(request).set_speed, match_id, speed)


@router.post("/matches/{match_id}/tactics", response_model=MatchStateResponse)
def update_match_tactics(
    request: Request, match_id: str, body: MatchTacticsUpdateRequest
) -> MatchStateResponse:
    return _lookup_or_404(
        _manager(request).update_tactics, match_id, body.home_tactics, body.away_tactics
    )


@router.post("/matches/{match_id}/substitutions", response_model=ManualSubstitutionResponse)
def apply_manual_substitution(
    request: Request, match_id: str, body: ManualSubstitutionRequest
) -> ManualSubstitutionResponse:
    return _lookup_or_404(_manager(request).apply_manual_substitution, match_id, body)


@router.get("/matches/{match_id}/events", response_model=list[MatchEvent])
def get_match_events(request: Request, match_id: str) -> list[MatchEvent]:
    return list(_lookup_or_404(_manager(request).get_events, match_id))


@router.get("/matches/{match_id}/statistics", response_model=MatchStatisticsResponse)
def get_match_statistics(request: Request, match_id: str) -> MatchStatisticsResponse:
    return _lookup_or_404(_manager(request).get_statistics, match_id)


@router.get("/matches/{match_id}/replay", response_model=MatchReplay)
def get_match_replay(request: Request, match_id: str) -> MatchReplay:
    return _lookup_or_404(_manager(request).get_replay, match_id)


@router.get("/matches/{match_id}/snapshot", response_model=MatchStreamMessage)
def get_match_snapshot(request: Request, match_id: str) -> MatchStreamMessage:
    return _lookup_or_404(_manager(request).get_snapshot, match_id)
