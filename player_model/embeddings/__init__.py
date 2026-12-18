"""Typed player conditioning representations for player-aware policies (§11.5)."""

from player_model.embeddings.conditioning import (
    PlayerConditioningVector,
    extract_conditioning_vector,
)

__all__ = [
    "PlayerConditioningVector",
    "extract_conditioning_vector",
]
