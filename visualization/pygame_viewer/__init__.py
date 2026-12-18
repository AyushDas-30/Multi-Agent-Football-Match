"""Pygame 2D viewer package for live and replayed 22-agent football matches."""

from __future__ import annotations

from typing import Any

from visualization.pygame_viewer.hud import (
    HudSnapshot,
    build_hud_snapshot,
    format_event_line,
    format_match_clock,
    format_possession_summary,
)
from visualization.pygame_viewer.projection import PitchTransform, ViewportConfig

__all__ = [
    "HudSnapshot",
    "PitchTransform",
    "PygameMatchRenderer",
    "ViewportConfig",
    "build_hud_snapshot",
    "format_event_line",
    "format_match_clock",
    "format_possession_summary",
    "main",
    "run_live_viewer",
    "run_replay_viewer",
]


def __getattr__(name: str) -> Any:
    if name in {"main", "run_live_viewer", "run_replay_viewer"}:
        from visualization.pygame_viewer import app

        return getattr(app, name)
    if name == "PygameMatchRenderer":
        from visualization.pygame_viewer.renderer import PygameMatchRenderer

        return PygameMatchRenderer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
