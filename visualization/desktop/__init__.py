"""PySide6 desktop interface backed by the FastAPI simulation service (§17, §18 Milestone 8)."""

from __future__ import annotations

from typing import Any

from visualization.desktop.client import BackendBridge, SavedLineupPreset, SequenceStreamTracker

__all__ = [
    "BackendBridge",
    "FootballDesktopWindow",
    "PitchCanvasWidget",
    "SavedLineupPreset",
    "SequenceStreamTracker",
    "run_desktop_app",
]


def __getattr__(name: str) -> Any:
    if name in {"FootballDesktopWindow", "run_desktop_app"}:
        from visualization.desktop import main_window

        return getattr(main_window, name)
    if name == "PitchCanvasWidget":
        from visualization.desktop.pitch_widget import PitchCanvasWidget

        return PitchCanvasWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
