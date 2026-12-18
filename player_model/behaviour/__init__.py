"""Contextual event-level behavioural datasets, splits, and player fingerprints (§7.4, §11.3)."""

from player_model.behaviour.extractor import (
    build_behavioural_dataset,
    build_contextual_behaviour_examples,
    classify_pitch_zone,
    extract_player_behavioural_profiles,
    map_event_to_action_label,
)
from player_model.behaviour.schemas import (
    BehaviouralActionLabel,
    BehaviouralConfig,
    BehaviouralDataset,
    CoarseDecisionClass,
    ContextualBehaviourExample,
    PassDirectionBin,
    PassLengthBin,
    PitchZone,
    PlayerBehaviouralProfile,
    RiskTier,
)
from player_model.behaviour.splits import (
    BehaviouralSplitResult,
    assert_disjoint_splits,
    split_behaviour_by_matches,
    split_behaviour_by_players,
    split_behaviour_temporal,
)
from player_model.behaviour.storage import (
    export_examples_parquet,
    load_behavioural_dataset,
    save_behavioural_dataset,
    select_player_behaviour,
)

__all__ = [
    "BehaviouralActionLabel",
    "BehaviouralConfig",
    "BehaviouralDataset",
    "BehaviouralSplitResult",
    "CoarseDecisionClass",
    "ContextualBehaviourExample",
    "PassDirectionBin",
    "PassLengthBin",
    "PitchZone",
    "PlayerBehaviouralProfile",
    "RiskTier",
    "assert_disjoint_splits",
    "build_behavioural_dataset",
    "build_contextual_behaviour_examples",
    "classify_pitch_zone",
    "export_examples_parquet",
    "extract_player_behavioural_profiles",
    "load_behavioural_dataset",
    "map_event_to_action_label",
    "save_behavioural_dataset",
    "select_player_behaviour",
    "split_behaviour_by_matches",
    "split_behaviour_by_players",
    "split_behaviour_temporal",
]
