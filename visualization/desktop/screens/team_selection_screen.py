"""Screen 2: Match side names, formations, and simulation settings (Step 33)."""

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
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from backend.api.schemas.api_models import PolicyChoice
from tactics.formations import FormationName
from visualization.desktop.client import BackendBridge


class TeamSelectionConfig(BaseModel):
    """Confirmed Screen 2 user-named sides, formations, and match run settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    competition: str = ""
    season: str = ""
    home_team_id: str = "home"
    away_team_id: str = "away"
    home_name: str = "Home XI"
    away_name: str = "Away XI"
    home_formation: FormationName = FormationName.FOUR_THREE_THREE
    away_formation: FormationName = FormationName.FOUR_THREE_THREE
    seed: int = 42
    nominal_half_seconds: float = 60.0
    max_ticks: int = 1200
    policy_variant: PolicyChoice = PolicyChoice.UTILITY
    use_tactical_controllers: bool = True


class TeamSelectionScreen(QWidget):
    """Screen 2 editable side names, formation choices, and match settings."""

    selectionConfirmed = Signal(object)

    def __init__(self, bridge: BackendBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bridge = bridge
        self._build_ui()
        self._update_summary()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        heading = QLabel("Match Sides, Formations & Settings")
        heading.setStyleSheet("font-size: 18px; font-weight: bold;")

        form = QFormLayout()
        self.home_name_edit = QLineEdit("Home XI")
        self.home_name_edit.setPlaceholderText("Enter Home side name...")
        self.away_name_edit = QLineEdit("Away XI")
        self.away_name_edit.setPlaceholderText("Enter Away side name...")
        self.home_formation_combo = QComboBox()
        self.away_formation_combo = QComboBox()
        for formation in FormationName:
            self.home_formation_combo.addItem(f"{formation.value}", formation)
            self.away_formation_combo.addItem(f"{formation.value}", formation)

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

        form.addRow("Home Side Name:", self.home_name_edit)
        form.addRow("Home Formation:", self.home_formation_combo)
        form.addRow("Away Side Name:", self.away_name_edit)
        form.addRow("Away Formation:", self.away_formation_combo)
        form.addRow("Random Seed:", self.seed_spin)
        form.addRow("Half Duration (s):", self.half_sec_spin)
        form.addRow("Agent Policy:", self.policy_combo)
        form.addRow("Tactics:", self.controllers_chk)

        self.summary_label = QLabel("")
        self.status_label = QLabel("Next screen starts with 11 empty slots per side (no auto-fill).")
        self.status_label.setStyleSheet("color: #9bb1c9;")

        btn_row = QHBoxLayout()
        self.continue_btn = QPushButton("Next: Build Starting XIs Manually")
        self.continue_btn.setMinimumHeight(34)
        self.continue_btn.clicked.connect(self._confirm_selection)
        btn_row.addStretch(1)
        btn_row.addWidget(self.continue_btn)

        self.home_name_edit.textChanged.connect(self._update_summary)
        self.away_name_edit.textChanged.connect(self._update_summary)
        self.home_formation_combo.currentIndexChanged.connect(self._update_summary)
        self.away_formation_combo.currentIndexChanged.connect(self._update_summary)

        root.addWidget(heading)
        root.addLayout(form)
        root.addWidget(self.summary_label)
        root.addWidget(self.status_label)
        root.addStretch(1)
        root.addLayout(btn_row)

    def _update_summary(self) -> None:
        h_name = self.home_name_edit.text().strip()
        a_name = self.away_name_edit.text().strip()
        if not h_name or not a_name:
            self.summary_label.setText("Enter names for both sides.")
            self.summary_label.setStyleSheet("color: #f07878;")
            self.continue_btn.setEnabled(False)
            return
        if h_name.casefold() == a_name.casefold():
            self.summary_label.setText("Home and away side names must be distinct.")
            self.summary_label.setStyleSheet("color: #f07878;")
            self.continue_btn.setEnabled(False)
            return
        h_form = FormationName(self.home_formation_combo.currentData())
        a_form = FormationName(self.away_formation_combo.currentData())
        self.summary_label.setStyleSheet("color: #9be0aa;")
        self.summary_label.setText(
            f"Fixture: {h_name} ({h_form.value}) vs {a_name} ({a_form.value})"
        )
        self.continue_btn.setEnabled(True)

    def current_config(self) -> TeamSelectionConfig:
        """Return currently entered Screen 2 match configuration."""
        return TeamSelectionConfig(
            home_team_id="home",
            away_team_id="away",
            home_name=self.home_name_edit.text().strip() or "Home XI",
            away_name=self.away_name_edit.text().strip() or "Away XI",
            home_formation=FormationName(self.home_formation_combo.currentData()),
            away_formation=FormationName(self.away_formation_combo.currentData()),
            seed=int(self.seed_spin.value()),
            nominal_half_seconds=float(self.half_sec_spin.value()),
            policy_variant=PolicyChoice(self.policy_combo.currentData()),
            use_tactical_controllers=self.controllers_chk.isChecked(),
        )

    def _confirm_selection(self) -> None:
        self.selectionConfirmed.emit(self.current_config())
