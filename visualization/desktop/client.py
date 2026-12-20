"""HTTP/TestClient FastAPI bridge, lineup persistence, and sequence gap recovery (§17.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel, ConfigDict

from analytics.reports.match_analytics import MatchAnalyticsReport
from backend.api.schemas.api_models import (
    CompetitionSummary,
    ExperimentResultsResponse,
    ExperimentStatusResponse,
    GlobalPlayerSearchResponse,
    LineupPreviewPlayer,
    ManualSubstitutionRequest,
    ManualSubstitutionResponse,
    MatchCreateRequest,
    MatchPreviewRequest,
    MatchPreviewResponse,
    MatchStateResponse,
    MatchStatisticsResponse,
    MatchStreamMessage,
    MatchTacticsUpdateRequest,
    PlayerDetailResponse,
    PlayerSeasonSummary,
    PlayerSummary,
    SeasonSummary,
    TeamLineupSelection,
    TeamSummary,
)
from backend.main import create_app
from simulation.events.schemas import MatchEvent
from simulation.replay.schemas import MatchReplay
from tactics.formations import FormationName
from tactics.instructions import TeamInstruction


class SavedLineupPreset(BaseModel):
    """Named saved lineup/tactics preset persisted cleanly for Screen 1 Home."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preset_name: str
    competition: str | None = None
    season: str | None = None
    home: TeamLineupSelection
    away: TeamLineupSelection
    home_tactics: TeamInstruction
    away_tactics: TeamInstruction


class SequenceStreamTracker:
    """Enforces monotonic sequence numbers and flags snapshot recovery on gaps (§17.1)."""

    def __init__(self) -> None:
        self.last_sequence_number: int = -1

    def reset(self) -> None:
        self.last_sequence_number = -1

    def apply_message(self, message: MatchStreamMessage) -> tuple[bool, bool]:
        """Return (accepted, needs_snapshot_resync) for an incoming stream message."""
        seq = message.sequence_number
        if message.is_snapshot:
            if seq < self.last_sequence_number:
                return False, False
            self.last_sequence_number = seq
            return True, False
        if seq <= self.last_sequence_number:
            return False, False
        if self.last_sequence_number >= 0 and seq > self.last_sequence_number + 1:
            return False, True
        self.last_sequence_number = seq
        return True, False


class BackendBridge:
    """Unified client talking only to FastAPI REST routes (in-process or remote URL)."""

    def __init__(
        self,
        *,
        api_url: str | None = None,
        data_dir: str | Path = "data",
        results_dir: str | Path = "experiments/results",
        presets_path: str | Path = "experiments/results/saved_lineups.json",
    ) -> None:
        self.api_url = api_url
        self.presets_path = Path(presets_path)
        if api_url:
            self._client: httpx.Client | TestClient = httpx.Client(
                base_url=api_url.rstrip("/"), timeout=15.0
            )
            self._owns_app = False
        else:
            app = create_app(data_dir=data_dir, results_dir=results_dir)
            self._client = TestClient(app)
            self._client.__enter__()
            self._owns_app = True

    def close(self) -> None:
        """Close underlying HTTP client and stop embedded FastAPI match workers."""
        if isinstance(self._client, TestClient):
            self._client.__exit__(None, None, None)
        else:
            self._client.close()

    def _get(self, path: str, **params: Any) -> Any:
        cleaned = {k: v for k, v in params.items() if v is not None}
        resp = self._client.get(path, params=cleaned)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: BaseModel | dict[str, Any] | None = None, **params: Any) -> Any:
        cleaned = {k: v for k, v in params.items() if v is not None}
        json_data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        resp = self._client.post(path, json=json_data, params=cleaned)
        resp.raise_for_status()
        return resp.json()

    def list_competitions(self) -> tuple[CompetitionSummary, ...]:
        return tuple(CompetitionSummary.model_validate(item) for item in self._get("/competitions"))

    def list_seasons(self, competition: str | None = None) -> tuple[SeasonSummary, ...]:
        return tuple(
            SeasonSummary.model_validate(item)
            for item in self._get("/seasons", competition=competition)
        )

    def list_teams(
        self, competition: str | None = None, season: str | None = None
    ) -> tuple[TeamSummary, ...]:
        return tuple(
            TeamSummary.model_validate(item)
            for item in self._get("/teams", competition=competition, season=season)
        )

    def list_team_players(
        self,
        team_id: str,
        *,
        competition: str | None = None,
        season: str | None = None,
        position: str | None = None,
        search: str | None = None,
    ) -> tuple[PlayerSummary, ...]:
        return tuple(
            PlayerSummary.model_validate(item)
            for item in self._get(
                f"/teams/{team_id}/players",
                competition=competition,
                season=season,
                position=position,
                search=search,
            )
        )

    def search_players(
        self,
        query: str = "",
        *,
        position: str | None = None,
        limit: int = 50,
        include_baseline: bool = True,
        offline: bool = False,
    ) -> GlobalPlayerSearchResponse:
        return GlobalPlayerSearchResponse.model_validate(
            self._get(
                "/players/search",
                q=query,
                position=position,
                limit=limit,
                include_baseline=include_baseline,
                offline=offline,
            )
        )

    def get_player_detail(
        self,
        player_id: str,
        *,
        team_id: str | None = None,
        competition: str | None = None,
        season: str | None = None,
        provider: str | None = None,
        on_date: str | None = None,
        offline: bool = False,
    ) -> PlayerDetailResponse:
        return PlayerDetailResponse.model_validate(
            self._get(
                f"/players/{player_id}",
                team_id=team_id,
                competition=competition,
                season=season,
                provider=provider,
                on_date=on_date,
                offline=offline,
            )
        )

    def get_player_seasons(
        self,
        player_id: str,
        *,
        provider: str | None = None,
        competition: str | None = None,
        season: str | None = None,
    ) -> tuple[PlayerSeasonSummary, ...]:
        return tuple(
            PlayerSeasonSummary.model_validate(item)
            for item in self._get(
                f"/players/{player_id}/seasons",
                provider=provider,
                competition=competition,
                season=season,
            )
        )

    def preview_match(self, req: MatchPreviewRequest) -> MatchPreviewResponse:
        return MatchPreviewResponse.model_validate(self._post("/matches/preview", req))

    def create_match(self, req: MatchCreateRequest) -> MatchStateResponse:
        return MatchStateResponse.model_validate(self._post("/matches", req))

    def list_matches(self) -> tuple[MatchStateResponse, ...]:
        return tuple(MatchStateResponse.model_validate(item) for item in self._get("/matches"))

    def get_match(self, match_id: str) -> MatchStateResponse:
        return MatchStateResponse.model_validate(self._get(f"/matches/{match_id}"))

    def pause_match(self, match_id: str) -> MatchStateResponse:
        return MatchStateResponse.model_validate(self._post(f"/matches/{match_id}/pause"))

    def resume_match(self, match_id: str) -> MatchStateResponse:
        return MatchStateResponse.model_validate(self._post(f"/matches/{match_id}/resume"))

    def stop_match(self, match_id: str) -> MatchStateResponse:
        return MatchStateResponse.model_validate(self._post(f"/matches/{match_id}/stop"))

    def step_match(self, match_id: str, ticks: int = 1) -> MatchStateResponse:
        return MatchStateResponse.model_validate(
            self._post(f"/matches/{match_id}/step", {"ticks": ticks})
        )

    def set_match_speed(self, match_id: str, speed: float) -> MatchStateResponse:
        return MatchStateResponse.model_validate(
            self._post(f"/matches/{match_id}/speed", speed=speed)
        )

    def apply_manual_substitution(
        self, match_id: str, req: ManualSubstitutionRequest
    ) -> ManualSubstitutionResponse:
        return ManualSubstitutionResponse.model_validate(
            self._post(f"/matches/{match_id}/substitutions", req)
        )

    def update_match_tactics(
        self, match_id: str, home_tactics: TeamInstruction | None, away_tactics: TeamInstruction | None
    ) -> MatchStateResponse:
        req = MatchTacticsUpdateRequest(home_tactics=home_tactics, away_tactics=away_tactics)
        return MatchStateResponse.model_validate(self._post(f"/matches/{match_id}/tactics", req))

    def get_match_events(self, match_id: str) -> tuple[MatchEvent, ...]:
        return tuple(
            MatchEvent.model_validate(item) for item in self._get(f"/matches/{match_id}/events")
        )

    def get_match_statistics(self, match_id: str) -> MatchStatisticsResponse:
        return MatchStatisticsResponse.model_validate(self._get(f"/matches/{match_id}/statistics"))

    def get_match_replay(self, match_id: str) -> MatchReplay:
        return MatchReplay.model_validate(self._get(f"/matches/{match_id}/replay"))

    def get_match_snapshot(self, match_id: str) -> MatchStreamMessage:
        return MatchStreamMessage.model_validate(self._get(f"/matches/{match_id}/snapshot"))

    def get_match_analytics(self, match_id: str) -> MatchAnalyticsReport:
        return MatchAnalyticsReport.model_validate(self._get(f"/matches/{match_id}/analytics"))

    def list_experiments(self) -> tuple[ExperimentStatusResponse, ...]:
        return tuple(
            ExperimentStatusResponse.model_validate(item) for item in self._get("/experiments")
        )

    def get_experiment_results(self, experiment_id: str) -> ExperimentResultsResponse:
        return ExperimentResultsResponse.model_validate(
            self._get(f"/experiments/{experiment_id}/results")
        )

    def load_saved_lineups(self) -> tuple[SavedLineupPreset, ...]:
        if not self.presets_path.exists():
            return ()
        raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
        return tuple(SavedLineupPreset.model_validate(item) for item in raw)

    def save_lineup_preset(self, preset: SavedLineupPreset) -> None:
        existing = [p for p in self.load_saved_lineups() if p.preset_name != preset.preset_name]
        existing.insert(0, preset)
        self.presets_path.parent.mkdir(parents=True, exist_ok=True)
        self.presets_path.write_text(
            json.dumps([p.model_dump(mode="json") for p in existing[:20]], indent=2),
            encoding="utf-8",
        )
