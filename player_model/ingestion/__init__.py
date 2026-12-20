"""Real player data ingestion adapters, provenance schemas, and storage (§6)."""

from __future__ import annotations

from typing import Any

from player_model.ingestion.provider import PlayerDataProvider
from player_model.ingestion.schemas import (
    DataProvenance,
    IngestedDatasetBundle,
    IngestedEventRecord,
    IngestedMatchRecord,
    PlayerIdentityRecord,
    RawSeasonStatsRecord,
)
from player_model.ingestion.statsbomb import (
    STATS_BOMB_POSITION_TO_ROLE,
    STATSBOMB_OPEN_DATA_BASE_URL,
    StatsBombOpenDataProvider,
    fetch_statsbomb_open_data,
    statsbomb_coords_to_pitch_m,
)
from player_model.ingestion.storage import load_ingested_dataset, save_ingested_dataset

__all__ = [
    "BundleCoverageReport",
    "ClubCoverageSample",
    "ClubMembershipRecord",
    "ClubRegistrationRecord",
    "DEFAULT_FEATURE_COVERAGE_MATRIX",
    "DataProvenance",
    "DataSnapshotSyncManager",
    "DerivedEventFeatures",
    "FeatureCoverageEntry",
    "FiveLeagueBudgetEstimate",
    "IngestedDatasetBundle",
    "IngestedEventRecord",
    "IngestedMatchRecord",
    "LibraryStatus",
    "OptionalLibraryUnavailableError",
    "PlayerAvailabilityRecord",
    "PlayerDataProvider",
    "PlayerIdentityRecord",
    "PlayerIdentityRegistry",
    "PlayerRegistrationRecord",
    "ProviderIdMapping",
    "ProviderReadinessReport",
    "RawSeasonStatsRecord",
    "RegistrationsSnapshot",
    "RegistrySnapshot",
    "STATSBOMB_OPEN_DATA_BASE_URL",
    "STATS_BOMB_POSITION_TO_ROLE",
    "SUPPORTED_LIBRARIES",
    "SnapshotDiffSummary",
    "SnapshotSyncStatus",
    "SquadEligibilityReport",
    "SquadRegistrationStore",
    "StatsBombOpenDataProvider",
    "SyncRunResult",
    "TransferRecord",
    "build_bundle_coverage_report",
    "compute_bundle_diff",
    "deduplicate_bundle",
    "derive_event_features_from_bundle",
    "estimate_five_league_requests",
    "evaluate_provider_readiness",
    "fetch_statsbomb_open_data",
    "load_identity_registry",
    "load_ingested_dataset",
    "load_kloppy_dataset",
    "load_soccerdata_reader",
    "load_squad_registrations",
    "load_statsbombpy_matches",
    "make_internal_player_id",
    "make_internal_team_id",
    "probe_api_football",
    "probe_installed_libraries",
    "probe_sportmonks",
    "save_identity_registry",
    "save_ingested_dataset",
    "save_squad_registrations",
    "statsbomb_coords_to_pitch_m",
    "validate_supplemental_import",
]

_COVERAGE_EXPORTS = frozenset(
    {
        "ClubCoverageSample",
        "FiveLeagueBudgetEstimate",
        "ProviderReadinessReport",
        "estimate_five_league_requests",
        "evaluate_provider_readiness",
        "probe_api_football",
        "probe_sportmonks",
        "validate_supplemental_import",
    }
)


_REGISTRY_EXPORTS = frozenset(
    {
        "ClubMembershipRecord",
        "PlayerIdentityRegistry",
        "ProviderIdMapping",
        "RegistrySnapshot",
        "load_identity_registry",
        "make_internal_player_id",
        "make_internal_team_id",
        "save_identity_registry",
    }
)


_REGISTRATION_EXPORTS = frozenset(
    {
        "ClubRegistrationRecord",
        "PlayerAvailabilityRecord",
        "PlayerRegistrationRecord",
        "RegistrationsSnapshot",
        "SquadEligibilityReport",
        "SquadRegistrationStore",
        "TransferRecord",
        "load_squad_registrations",
        "save_squad_registrations",
    }
)


_SYNC_EXPORTS = frozenset(
    {
        "DataSnapshotSyncManager",
        "SnapshotDiffSummary",
        "SnapshotSyncStatus",
        "SyncRunResult",
        "compute_bundle_diff",
        "deduplicate_bundle",
    }
)

_LIBRARY_EXPORTS = frozenset(
    {
        "BundleCoverageReport",
        "DEFAULT_FEATURE_COVERAGE_MATRIX",
        "DerivedEventFeatures",
        "FeatureCoverageEntry",
        "LibraryStatus",
        "OptionalLibraryUnavailableError",
        "SUPPORTED_LIBRARIES",
        "build_bundle_coverage_report",
        "derive_event_features_from_bundle",
        "load_kloppy_dataset",
        "load_soccerdata_reader",
        "load_statsbombpy_matches",
        "probe_installed_libraries",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COVERAGE_EXPORTS:
        from player_model.ingestion import provider_coverage

        return getattr(provider_coverage, name)
    if name in _REGISTRY_EXPORTS:
        from player_model.ingestion import registry

        return getattr(registry, name)
    if name in _REGISTRATION_EXPORTS:
        from player_model.ingestion import registrations

        return getattr(registrations, name)
    if name in _SYNC_EXPORTS:
        from player_model.ingestion import sync

        return getattr(sync, name)
    if name in _LIBRARY_EXPORTS:
        from player_model.ingestion import library_adapters

        return getattr(library_adapters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
