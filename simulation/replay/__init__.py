"""Deterministic match replay recording, persistence, and verification (§16.1)."""

from simulation.replay.period_transition import (
    pick_kickoff_taker,
    place_kickoff_taker_at_center,
    prepare_second_half_world,
)
from simulation.replay.player import (
    ReplayActionAgent,
    create_replay_engine,
    replay_recorded_match,
    step_replay_tick,
)
from simulation.replay.recorder import (
    ReplayRecorder,
    hash_world_state,
    load_replay,
    save_replay,
)
from simulation.replay.schemas import (
    MatchReplay,
    RecordedTickInputs,
    ReplayVerificationResult,
    ReproducibilityMetadata,
    StateHashRecord,
)

__all__ = [
    "MatchReplay",
    "RecordedTickInputs",
    "ReplayActionAgent",
    "ReplayRecorder",
    "ReplayVerificationResult",
    "ReproducibilityMetadata",
    "StateHashRecord",
    "create_replay_engine",
    "hash_world_state",
    "load_replay",
    "pick_kickoff_taker",
    "place_kickoff_taker_at_center",
    "prepare_second_half_world",
    "replay_recorded_match",
    "save_replay",
    "step_replay_tick",
]
