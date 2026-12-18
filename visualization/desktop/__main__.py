"""CLI module entrypoint: python -m visualization.desktop."""

from __future__ import annotations

from visualization.desktop.main_window import run_desktop_app

if __name__ == "__main__":
    raise SystemExit(run_desktop_app())
