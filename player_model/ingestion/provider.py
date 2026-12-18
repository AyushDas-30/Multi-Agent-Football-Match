"""Provider-agnostic ingestion protocol decoupling engine from data vendors (§6.2)."""

from __future__ import annotations

from typing import Protocol

from player_model.ingestion.schemas import IngestedDatasetBundle


class PlayerDataProvider(Protocol):
    """Protocol implemented by legal external or local dataset adapters."""

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier recorded in DataProvenance."""
        ...

    def load_dataset(
        self,
        competition_id: str | int,
        season_id: str | int,
        *,
        max_matches: int | None = None,
    ) -> IngestedDatasetBundle:
        """Load immutable raw data for one competition-season into canonical bundle."""
        ...
