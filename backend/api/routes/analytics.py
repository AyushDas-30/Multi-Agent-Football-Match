"""Match analytics REST route serving §15 xG/xA, heatmaps, networks, and ratings."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from analytics.reports.match_analytics import MatchAnalyticsReport
from backend.services.match_manager import MatchSessionManager

router = APIRouter(tags=["analytics"])


def _manager(request: Request) -> MatchSessionManager:
    return request.app.state.matches


@router.get("/matches/{match_id}/analytics", response_model=MatchAnalyticsReport)
def get_match_analytics(request: Request, match_id: str) -> MatchAnalyticsReport:
    try:
        return _manager(request).get_analytics(match_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
