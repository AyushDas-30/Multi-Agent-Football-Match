"""Real player data ingestion adapters, provenance schemas, and storage (§6)."""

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
    "DataProvenance",
    "IngestedDatasetBundle",
    "IngestedEventRecord",
    "IngestedMatchRecord",
    "PlayerDataProvider",
    "PlayerIdentityRecord",
    "RawSeasonStatsRecord",
    "STATSBOMB_OPEN_DATA_BASE_URL",
    "STATS_BOMB_POSITION_TO_ROLE",
    "StatsBombOpenDataProvider",
    "fetch_statsbomb_open_data",
    "load_ingested_dataset",
    "save_ingested_dataset",
    "statsbomb_coords_to_pitch_m",
]
