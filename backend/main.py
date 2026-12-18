"""FastAPI application factory and uvicorn entrypoint (§5, §17.1, §18 Milestone 8)."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from backend.api.routes.analytics import router as analytics_router
from backend.api.routes.catalog import router as catalog_router
from backend.api.routes.experiments import router as experiments_router
from backend.api.routes.matches import router as matches_router
from backend.api.websocket.matches_ws import router as matches_ws_router
from backend.services.catalog_service import CatalogService
from backend.services.experiment_service import ExperimentService
from backend.services.match_manager import MatchSessionManager


def create_app(
    *,
    data_dir: str | Path = "data",
    results_dir: str | Path = "experiments/results",
    reports_dir: str | Path = "experiments/reports",
) -> FastAPI:
    """Create configured FastAPI app independent of simulation core & PySide6 UI."""
    catalog = CatalogService(data_dir=data_dir)
    matches = MatchSessionManager(catalog=catalog)
    experiments = ExperimentService(results_dir=results_dir, reports_dir=reports_dir)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            matches.shutdown()

    application = FastAPI(
        title="22-Agent Football Simulation API",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.catalog = catalog
    application.state.matches = matches
    application.state.experiments = experiments
    application.include_router(analytics_router)
    application.include_router(catalog_router)
    application.include_router(matches_router)
    application.include_router(experiments_router)
    application.include_router(matches_ws_router)
    return application


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str):
    if name == "app":
        global _DEFAULT_APP
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 22-Agent Football FastAPI backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)

    import uvicorn

    configured = create_app(data_dir=args.data_dir)
    uvicorn.run(configured, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
