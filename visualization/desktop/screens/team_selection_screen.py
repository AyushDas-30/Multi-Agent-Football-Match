"""Screen 2: Competition, season, home club, away club, and simulation settings (§17.2)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import PolicyChoice, TeamSummary
from visualization.desktop.client import BackendBridge


class TeamSelectionConfig(BaseModel):
    """Confirmed Screen 2 competition, season, clubs, and run configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str
    season: str
    home_team_id: str
    away_team_id: str
    seed: int = 42
    nominal_half_seconds: float = 60.0
    max_ticks: int = 1200
    policy_variant: PolicyChoice = PolicyChoice.UTILITY
    use_tactical_controllers: bool = True


class TeamSelectionScreen(QWidget):
    """Screen 2 club, competition, and season selector."""

    selectionConfirmed = Signal(object)

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._teams: list[TeamSummary] = []
        self._build_ui()
        self._load_competitions()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Team, Competition & Season Selection")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")

        form = QFormLayout()
        self.comp_combo = QComboBox()
        self.season_combo = QComboBox()
        self.home_combo = QComboBox()
        self.away_combo = QComboBox()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        self.half_sec_spin = QDoubleSpinBox()
        self.half_sec_spin.setRange(5.0, 2700.0)
        self.half_sec_spin.setValue(60.0)
        self.policy_combo = QComboBox()
        self.policy_combo.addItem("Utility AI (Profile-Conditioned)", PolicyChoice.UTILITY)
        self.policy_combo.addItem("Baseline Rule-Based", PolicyChoice.BASELINE)
        self.controllers_chk = QCheckBox("Enable Dynamic 20-Tick Tactical Controllers")
        self.controllers_chk.setChecked(True)

        form.addRow("Competition:", self.comp_combo)
        form.addRow("Season:", self.season_combo)
        form.addRow("Home Club:", self.home_combo)
        form.addRow("Away Club:", self.away_combo)
        form.addRow("Random Seed:", self.seed_spin)
        form.addRow("Half Duration (s):", self.half_sec_spin)
        form.addRow("Agent Policy:", self.policy_combo)
        form.addRow("Tactics:", self.controllers_chk)

        self.summary_label = QLabel("")
        self.status_label = QLabel("")

        btn_row = QHBoxLayout()
        self.continue_btn = QPushButton("Next: Build Starting XI")
        self.continue_btn.setMinimumHeight(34)
        self.continue_btn.clicked.connect(self._confirm_selection)
        btn_row.addStretch(1)
        btn_row.addWidget(self.continue_btn)

        self.comp_combo.currentIndexChanged.connect(self._on_competition_changed)
        self.season_combo.currentIndexChanged.connect(self._on_season_changed)
        self.home_combo.currentIndexChanged.connect(self._update_summary)
        self.away_combo.currentIndexChanged.connect(self._update_summary)

        root.addWidget(heading)
        root.addLayout(form)
        root.addWidget(self.summary_label)
        root.addWidget(self.status_label)
        root.addStretch(1)
        root.addLayout(btn_row)

    def _load_competitions(self) -> None:
        self.comp_combo.blockSignals(True)
        self.comp_combo.clear()
        for comp in self.bridge.list_competitions():
            self.comp_combo.addItem(
                f"{comp.competition} ({comp.team_count} teams)", comp.competition
            )
        self.comp_combo.blockSignals(False)
        self._on_competition_changed()

    def _on_competition_changed(self) -> None:
        comp = self.comp_combo.currentData()
        self.season_combo.blockSignals(True)
        self.season_combo.clear()
        if comp:
            for item in self.bridge.list_seasons(competition=str(comp)):
                self.season_combo.addItem(f"{item.season} ({item.player_count} players)", item.season)
        self.season_combo.blockSignals(False)
        self._on_season_changed()

    def _on_season_changed(self) -> None:
        comp = self.comp_combo.currentData()
        season = self.season_combo.currentData()
        self._teams = list(self.bridge.list_teams(competition=comp, season=season))
        self.home_combo.blockSignals(True)
        self.away_combo.blockSignals(True)
        self.home_combo.clear()
        self.away_combo.clear()
        for t in self._teams:
            label = f"{t.team_name} ({t.player_count} players)"
            self.home_combo.addItem(label, t.team_id)
            self.away_combo.addItem(label, t.team_id)
        if len(self._teams) >= 2:
            self.home_combo.setCurrentIndex(0)
            self.away_combo.setCurrentIndex(1)
        self.home_combo.blockSignals(False)
        self.away_combo.blockSignals(False)
        self._update_summary()

    def _update_summary(self) -> None:
        h = self.home_combo.currentData()
        a = self.away_combo.currentData()
        if not h or not a:
            self.summary_label.setText("Select home and away teams.")
            self.continue_btn.setEnabled(False)
            return
        if h == a:
            self.summary_label.setText("Home and away clubs must be distinct.")
            self.summary_label.setStyleSheet("color: #f07878;")
            self.continue_btn.setEnabled(False)
            return
        self.summary_label.setStyleSheet("color: #9be0aa;")
        self.summary_label.setText(
            f"Fixture ready: {self.home_combo.currentText()} vs {self.away_combo.currentText()}"
        )
        self.continue_btn.setEnabled(True)

    def current_config(self) -> TeamSelectionConfig:
        """Return currently selected Screen 2 fixture configuration."""
        return TeamSelectionConfig(
            competition=str(self.comp_combo.currentData() or ""),
            season=str(self.season_combo.currentData() or ""),
            home_team_id=str(self.home_combo.currentData() or "home"),
            away_team_id=str(self.away_combo.currentData() or "away"),
            seed=int(self.seed_spin.value()),
            nominal_half_seconds=float(self.half_sec_spin.value()),
            policy_variant=PolicyChoice(self.policy_combo.currentData()),
            use_tactical_controllers=self.controllers_chk.isChecked(),
        )

    def _confirm_selection(self) -> None:
        self.selectionConfirmed.emit(self.current_config())
