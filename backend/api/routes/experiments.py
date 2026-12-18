"""Experiment endpoints for saved or tracked research runs (§17.1)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas.api_models import (
    ExperimentResultsResponse,
    ExperimentStartRequest,
    ExperimentStatusResponse,
)
from backend.services.experiment_service import ExperimentService

router = APIRouter(tags=["experiments"])


def _experiments(request: Request) -> ExperimentService:
    return request.app.state.experiments


@router.get("/experiments", response_model=list[ExperimentStatusResponse])
def list_experiments(request: Request) -> list[ExperimentStatusResponse]:
    return list(_experiments(request).list_experiments())


@router.post("/experiments", response_model=ExperimentStatusResponse)
def start_or_load_experiment(
    request: Request, body: ExperimentStartRequest
) -> ExperimentStatusResponse:
    try:
        return _experiments(request).start_or_load(body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/experiments/{experiment_id}", response_model=ExperimentStatusResponse)
def get_experiment_status(request: Request, experiment_id: str) -> ExperimentStatusResponse:
    status = _experiments(request).get_status(experiment_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id!r} not found.")
    return status


@router.get("/experiments/{experiment_id}/results", response_model=ExperimentResultsResponse)
def get_experiment_results(request: Request, experiment_id: str) -> ExperimentResultsResponse:
    res = _experiments(request).get_results(experiment_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id!r} not found.")
    return res
