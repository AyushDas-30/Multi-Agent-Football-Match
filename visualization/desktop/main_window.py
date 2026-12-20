"""Main PySide6 window uniting Screens 1-6 over FastAPI (§17.2, §18 Milestone 8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QListWidget,
    QMainWindow,
    QStackedWidget,
    QWidget,
)

from backend.api.schemas.api_models import MatchStateResponse, TeamLineupSelection
from visualization.desktop.client import BackendBridge, SavedLineupPreset
from visualization.desktop.screens import (
    HomeScreen,
    LineupBuilderScreen,
    MatchReportScreen,
    MatchViewerScreen,
    ResearchDashboardScreen,
    TacticalSetupScreen,
    TeamSelectionConfig,
    TeamSelectionScreen,
)

_DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #151b22;
    color: #e6ecf2;
    font-size: 13px;
}
QListWidget, QTableWidget, QTextEdit, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #1d2630;
    border: 1px solid #354354;
    border-radius: 4px;
    padding: 4px;
}
QPushButton {
    background-color: #2563a8;
    color: #ffffff;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover { background-color: #2f77c7; }
QPushButton:disabled { background-color: #36414f; color: #8c9aab; }
QGroupBox {
    border: 1px solid #354354;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 12px;
}
"""


class FootballDesktopWindow(QMainWindow):
    """Top-level PySide6 navigation container across Screens 1-6."""

    def __init__(
        self,
        bridge: BackendBridge | None = None,
        *,
        api_url: str | None = None,
        data_dir: str | Path = "data",
        results_dir: str | Path = "experiments/results",
    ) -> None:
        super().__init__()
        self.setWindowTitle("22-Agent Football Simulation Studio")
        self.resize(1280, 820)
        self.setStyleSheet(_DARK_STYLE)

        self.bridge = bridge or BackendBridge(
            api_url=api_url, data_dir=data_dir, results_dir=results_dir
        )
        self._owns_bridge = bridge is None
        self._fixture_cfg: TeamSelectionConfig | None = None
        self._home_sel: TeamLineupSelection | None = None
        self._away_sel: TeamLineupSelection | None = None

        central = QWidget()
        layout = QHBoxLayout(central)
        self.nav_list = QListWidget()
        self.nav_list.setFixedWidth(185)
        for name in (
            "1. Home",
            "2. Team Selection",
            "3. Lineup Builder",
            "4. Tactical Setup",
            "5. Match Viewer",
            "6. Match Report",
            "7. Research Dashboard",
        ):
            self.nav_list.addItem(name)

        self.stack = QStackedWidget()
        self.home_screen = HomeScreen(self.bridge)
        self.team_screen = TeamSelectionScreen(self.bridge)
        self.lineup_screen = LineupBuilderScreen(self.bridge)
        self.tactics_screen = TacticalSetupScreen(self.bridge)
        self.viewer_screen = MatchViewerScreen(self.bridge)
        self.report_screen = MatchReportScreen(self.bridge)
        self.research_screen = ResearchDashboardScreen(self.bridge)

        for screen in (
            self.home_screen,
            self.team_screen,
            self.lineup_screen,
            self.tactics_screen,
            self.viewer_screen,
            self.report_screen,
            self.research_screen,
        ):
            self.stack.addWidget(screen)

        layout.addWidget(self.nav_list)
        layout.addWidget(self.stack, stretch=1)
        self.setCentralWidget(central)

        self._wire_signals()
        self.navigate_to(0)

    def _wire_signals(self) -> None:
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        self.home_screen.createMatchRequested.connect(lambda: self.navigate_to(1))
        self.home_screen.openMatchRequested.connect(self._open_existing_match)
        self.home_screen.loadPresetRequested.connect(self._load_saved_preset)
        self.team_screen.selectionConfirmed.connect(self._on_teams_confirmed)
        self.lineup_screen.lineupsConfirmed.connect(self._on_lineups_confirmed)
        self.tactics_screen.matchLaunched.connect(self._on_match_launched)
        self.viewer_screen.openReportRequested.connect(self._open_match_report)

    def navigate_to(self, index: int) -> None:
        self.nav_list.blockSignals(True)
        self.nav_list.setCurrentRow(index)
        self.nav_list.blockSignals(False)
        self.stack.setCurrentIndex(index)
        if index == 0:
            self.home_screen.refresh()

    def _on_nav_changed(self, index: int) -> None:
        if index == 2 and self._fixture_cfg is None:
            self._on_teams_confirmed(self.team_screen.current_config(), switch=False)
        elif index == 3 and (self._home_sel is None or self._away_sel is None):
            if self._fixture_cfg is None:
                self._on_teams_confirmed(self.team_screen.current_config(), switch=False)
            home_s, away_s = self.lineup_screen.current_selections()
            self._home_sel, self._away_sel = home_s, away_s
            self.tactics_screen.load_setup(self._fixture_cfg, home_s, away_s)  # type: ignore[arg-type]
        self.stack.setCurrentIndex(index)
        if index == 0:
            self.home_screen.refresh()

    def _on_teams_confirmed(self, cfg: TeamSelectionConfig, *, switch: bool = True) -> None:
        self._fixture_cfg = cfg
        self.lineup_screen.load_fixture(cfg)
        self._home_sel, self._away_sel = self.lineup_screen.current_selections()
        if switch:
            self.navigate_to(2)

    def _on_lineups_confirmed(
        self, home_sel: TeamLineupSelection, away_sel: TeamLineupSelection
    ) -> None:
        assert self._fixture_cfg is not None
        self._home_sel = home_sel
        self._away_sel = away_sel
        self.tactics_screen.load_setup(self._fixture_cfg, home_sel, away_sel)
        self.navigate_to(3)

    def _on_match_launched(self, state: MatchStateResponse) -> None:
        self.viewer_screen.bind_match(state, start_paused=True)
        self.home_screen.refresh()
        self.navigate_to(4)

    def _open_existing_match(self, match_id: str, as_report: bool) -> None:
        if as_report:
            self._open_match_report(match_id)
            return
        state = self.bridge.get_match(match_id)
        self.viewer_screen.bind_match(state, start_paused=True)
        self.navigate_to(4)

    def _open_match_report(self, match_id: str) -> None:
        self.report_screen.load_match_report(match_id)
        self.navigate_to(5)

    def _load_saved_preset(self, preset: SavedLineupPreset) -> None:
        cfg = TeamSelectionConfig(
            competition=preset.competition or "",
            season=preset.season or "",
            home_team_id=preset.home.team_id,
            away_team_id=preset.away.team_id,
            home_name=preset.home.team_name or preset.home.team_id,
            away_name=preset.away.team_name or preset.away.team_id,
            home_formation=preset.home.formation,
            away_formation=preset.away.formation,
        )
        self._fixture_cfg = cfg
        self.lineup_screen.load_fixture(cfg, home_lineup=preset.home, away_lineup=preset.away)
        self._home_sel, self._away_sel = preset.home, preset.away
        self.tactics_screen.load_setup(
            cfg,
            preset.home,
            preset.away,
            home_tactics=preset.home_tactics,
            away_tactics=preset.away_tactics,
        )
        self.navigate_to(2)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.viewer_screen._tick_timer.stop()
        self.report_screen._replay_timer.stop()
        if self._owns_bridge:
            self.bridge.close()
        super().closeEvent(event)


def run_desktop_app(argv: list[str] | None = None) -> int:
    """Launch PySide6 FootballDesktopWindow connected to local or remote FastAPI."""
    parser = argparse.ArgumentParser(description="Launch the 22-Agent Football PySide6 Studio.")
    parser.add_argument("--api-url", default=None, help="Optional running FastAPI URL.")
    parser.add_argument("--data-dir", default="data", help="Profiles/data directory path.")
    parser.add_argument("--results-dir", default="experiments/results", help="Results directory.")
    parser.add_argument("--headless-smoke", action="store_true", help="Instantiate window and exit.")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    window = FootballDesktopWindow(
        api_url=args.api_url,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
    )
    if args.headless_smoke:
        window.close()
        return 0
    window.show()
    return int(app.exec())
