"""Modular PySide6 desktop screens for Screens 1-6 (§17.2)."""

from visualization.desktop.screens.home_screen import HomeScreen
from visualization.desktop.screens.lineup_builder_screen import LineupBuilderScreen
from visualization.desktop.screens.match_report_screen import MatchReportScreen
from visualization.desktop.screens.match_viewer_screen import MatchViewerScreen
from visualization.desktop.screens.research_dashboard_screen import ResearchDashboardScreen
from visualization.desktop.screens.tactical_setup_screen import TacticalSetupScreen
from visualization.desktop.screens.team_selection_screen import TeamSelectionConfig, TeamSelectionScreen

__all__ = [
    "HomeScreen",
    "LineupBuilderScreen",
    "MatchReportScreen",
    "MatchViewerScreen",
    "ResearchDashboardScreen",
    "TacticalSetupScreen",
    "TeamSelectionConfig",
    "TeamSelectionScreen",
]
