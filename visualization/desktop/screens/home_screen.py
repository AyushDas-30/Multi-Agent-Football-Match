"""Screen 1: Home dashboard for launching matches, recent runs, and saved lineups (§17.2)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import MatchStateResponse
from visualization.desktop.client import BackendBridge, SavedLineupPreset


class HomeScreen(QWidget):
    """Screen 1 landing hub linking to match creation, recent matches, and saved presets."""

    createMatchRequested = Signal()
    openMatchRequested = Signal(str, bool)
    loadPresetRequested = Signal(object)

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._recent_matches: dict[str, MatchStateResponse] = {}
        self._presets: dict[str, SavedLineupPreset] = {}
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        title = QLabel("22-Agent Football Simulation Studio")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        subtitle = QLabel(
            "Configure clubs, Starting XIs, formations, and tactics powered by FastAPI and the deterministic simulation engine."
        )
        subtitle.setWordWrap(True)

        actions_row = QHBoxLayout()
        self.create_btn = QPushButton("Create Match")
        self.create_btn.setMinimumHeight(36)
        self.create_btn.clicked.connect(lambda _=False: self.createMatchRequested.emit())
        self.refresh_btn = QPushButton("Refresh Lists")
        self.refresh_btn.clicked.connect(self.refresh)
        actions_row.addWidget(self.create_btn)
        actions_row.addWidget(self.refresh_btn)
        actions_row.addStretch(1)

        lists_row = QHBoxLayout()
        recent_col = QVBoxLayout()
        recent_col.addWidget(QLabel("Recent Simulations"))
        self.recent_list = QListWidget()
        self.recent_list.itemDoubleClicked.connect(self._open_selected_match)
        open_viewer_btn = QPushButton("Open in Match Viewer")
        open_viewer_btn.clicked.connect(lambda: self._open_selected_match(as_report=False))
        open_report_btn = QPushButton("Open Match Report & Replay")
        open_report_btn.clicked.connect(lambda: self._open_selected_match(as_report=True))
        recent_btns = QHBoxLayout()
        recent_btns.addWidget(open_viewer_btn)
        recent_btns.addWidget(open_report_btn)
        recent_col.addWidget(self.recent_list)
        recent_col.addLayout(recent_btns)

        preset_col = QVBoxLayout()
        preset_col.addWidget(QLabel("Saved Lineups"))
        self.presets_list = QListWidget()
        load_preset_btn = QPushButton("Load Selected Preset")
        load_preset_btn.clicked.connect(self._load_selected_preset)
        preset_col.addWidget(self.presets_list)
        preset_col.addWidget(load_preset_btn)

        lists_row.addLayout(recent_col, stretch=1)
        lists_row.addLayout(preset_col, stretch=1)

        note_lbl = QLabel(
            "Open Screen 7 (Research Dashboard) to inspect E1-E8 comparisons, provenance, and realism checks."
        )
        note_lbl.setStyleSheet("color: #98a8b8; font-style: italic;")

        root.addWidget(title)
        root.addWidget(subtitle)
        root.addLayout(actions_row)
        root.addLayout(lists_row, stretch=1)
        root.addWidget(note_lbl)

    def refresh(self) -> None:
        """Reload recent backend matches and saved lineup presets."""
        self.recent_list.clear()
        self._recent_matches.clear()
        for match in self.bridge.list_matches():
            label = (
                f"{match.match_id} | {match.world.home_team_id} {match.world.home_score}-"
                f"{match.world.away_score} {match.world.away_team_id} ({match.status.value}, tick {match.tick})"
            )
            item = QListWidgetItem(label)
            item.setData(256, match.match_id)
            self.recent_list.addItem(item)
            self._recent_matches[match.match_id] = match

        self.presets_list.clear()
        self._presets.clear()
        for preset in self.bridge.load_saved_lineups():
            label = (
                f"{preset.preset_name} | {preset.home.team_id} ({preset.home.formation.value}) vs "
                f"{preset.away.team_id} ({preset.away.formation.value})"
            )
            item = QListWidgetItem(label)
            item.setData(256, preset.preset_name)
            self.presets_list.addItem(item)
            self._presets[preset.preset_name] = preset

    def _open_selected_match(self, _item=None, *, as_report: bool = False) -> None:
        current = self.recent_list.currentItem()
        if current is None:
            return
        match_id = str(current.data(256))
        self.openMatchRequested.emit(match_id, as_report)

    def _load_selected_preset(self) -> None:
        current = self.presets_list.currentItem()
        if current is None:
            return
        preset = self._presets.get(str(current.data(256)))
        if preset is not None:
            self.loadPresetRequested.emit(preset)
